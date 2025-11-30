import torch
import torch.nn.functional as F
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from datasets import load_dataset
import argparse
import numpy as np
from tqdm import tqdm
import json
import os
import math
import pennylane as qml
from typing import Optional, Union, List, Dict, Tuple

class SoftToHardRouter(nn.Module):
    """路由器组件 - 从训练代码中提取"""
    def __init__(self, d_model, total_training_steps=200000):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)
        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps
        
        self.force_classical_steps = 10000
        self.force_quantum_steps = 10000
        self.free_competition_start = 20000
        
        self.soft_temperature = 5.0
        self.hard_temperature = 0.01

    def get_current_phase_and_temperature(self):
        if isinstance(self.training_step, torch.Tensor):
            step = self.training_step.item()
        else:
            step = int(self.training_step)

        if step < self.force_classical_steps:
            phase = "force_classical"
            temperature = self.hard_temperature
            use_hard = True
        elif step < self.force_classical_steps + self.force_quantum_steps:
            phase = "force_quantum"
            temperature = self.hard_temperature
            use_hard = True
        else:
            remaining_steps = step - self.free_competition_start
            competition_total_steps = max(1, self.total_training_steps - self.free_competition_start)
            
            pure_soft_ratio = 0.1
            transition_ratio = 0.1
            
            pure_soft_steps = int(pure_soft_ratio * competition_total_steps)
            transition_steps = int(transition_ratio * competition_total_steps)
            
            if remaining_steps < pure_soft_steps:
                phase = "free_soft"
                temperature = self.soft_temperature
                use_hard = False
            elif remaining_steps < pure_soft_steps + transition_steps:
                phase = "free_transition"
                progress = (remaining_steps - pure_soft_steps) / max(1, transition_steps)
                temperature = self.hard_temperature + 0.5 * (self.soft_temperature - self.hard_temperature) * \
                              (1 + math.cos(math.pi * progress))
                hard_routing_prob = progress
                use_hard = torch.rand(1).item() < hard_routing_prob
            else:
                phase = "free_hard"
                temperature = self.hard_temperature
                use_hard = True

        return phase, temperature, use_hard

    def forward(self, x, force_evaluation_mode=False):
        logits = self.gate(x)
        phase, temperature, should_use_hard = self.get_current_phase_and_temperature()
        
        batch_size, seq_len, _ = x.shape
        
        if phase == "force_classical":
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 0] = 1.0
            phase_info = f"forced_classical"
        elif phase == "force_quantum":
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 1] = 1.0
            phase_info = f"forced_quantum"
        else:
            if should_use_hard:
                routing_weights = F.one_hot(torch.argmax(logits, dim=-1), num_classes=2).float()
                phase_info = f"free_{phase.replace('free_', '')}_hard"
            else:
                routing_weights = F.softmax(logits / temperature, dim=-1)
                phase_info = f"free_{phase.replace('free_', '')}_soft"
        
        routing_loss = torch.tensor(0.0, device=x.device)
        
        return routing_weights, routing_loss, phase_info, temperature

def create_qnode(q_device, n_qubits, n_layers=3):
    """创建量子节点"""
    try:
        dev = qml.device("default.qubit", wires=n_qubits)
        
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qffn_qnode(inputs, weights):
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real
                
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            
            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)
                
                if layer % 2 == 0:
                    for i in range(n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                else:
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits])
                    
                    for i in range(min(3, n_qubits - 1)):
                        qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])
            
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        return qffn_qnode
    except Exception as e:
        print(f"量子节点创建失败: {e}")
        return None

class QuantumFFN(nn.Module):
    """量子FFN组件"""
    def __init__(self, d_model, n_qubits, q_device, n_layers=3):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        self.proj_in = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_qubits),
            nn.LayerNorm(n_qubits)
        )
        
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model)
        )
        
        self.scale = nn.Parameter(torch.ones(1))
        
        # 创建量子层
        qnode = create_qnode(q_device, n_qubits, n_layers)
        if qnode is not None:
            weight_shapes = {"weights": (n_layers, n_qubits, 6)}
            self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
            self.use_quantum = True
        else:
            # 如果量子层创建失败，使用经典替代
            self.quantum_layer = nn.Linear(n_qubits, n_qubits)
            self.use_quantum = False
            print("使用经典替代量子层")
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.proj_in:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
        for module in self.proj_out:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x):
        orig_shape = x.shape[:-1]
        residual_flat = x.view(-1, self.d_model)
        
        x_proj = self.proj_in(x)
        flat = x_proj.view(-1, x_proj.size(-1))
        
        try:
            q_out = self.quantum_layer(flat)
            if torch.is_complex(q_out):
                q_out = q_out.real
        except Exception as e:
            # 如果量子层失败，使用输入
            q_out = flat
            print(f"量子层处理失败: {e}")
        
        out = self.proj_out(q_out)
        out = residual_flat + self.scale * out
        
        return out.view(*orig_shape, self.d_model)

class QuantumMoEFFN(nn.Module):
    """量子MoE FFN组件"""
    def __init__(self, original_ffn_components, d_model, n_qubits=8, q_device="default.qubit", 
                 total_training_steps=200000):
        super().__init__()
        self.d_model = d_model
        
        # 经典专家
        self.classical_expert = nn.ModuleDict(original_ffn_components)
        
        # 量子专家
        self.quantum_expert = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits,
            q_device=q_device
        )
        
        # 路由器
        self.router = SoftToHardRouter(d_model, total_training_steps)
        
        self.classical_scale = nn.Parameter(torch.ones(1))
        self.quantum_scale = nn.Parameter(torch.ones(1))
        
        self.last_routing_loss = torch.tensor(0.0)
        self.register_buffer('classical_usage_count', torch.tensor(0))
        self.register_buffer('quantum_usage_count', torch.tensor(0))
    
    def _forward_classical_expert(self, x):
        if 'fc1' in self.classical_expert and 'fc2' in self.classical_expert:
            hidden = self.classical_expert['fc1'](x)
            if 'activation_fn' in self.classical_expert:
                hidden = self.classical_expert['activation_fn'](hidden)
            else:
                hidden = F.gelu(hidden)
            output = self.classical_expert['fc2'](hidden)
        elif 'gate_proj' in self.classical_expert:
            gate = self.classical_expert['gate_proj'](x)
            up = self.classical_expert['up_proj'](x)
            if hasattr(self.classical_expert, 'act_fn'):
                gate = self.classical_expert['act_fn'](gate)
            else:
                gate = F.silu(gate)
            hidden = gate * up
            output = self.classical_expert['down_proj'](hidden)
        else:
            # 默认处理
            output = torch.zeros_like(x)
        return output
    
    def forward(self, x, force_evaluation_mode=True):  # 评估时默认启用评估模式
        routing_weights, routing_loss, phase, temperature = self.router(x, force_evaluation_mode)
        self.last_routing_loss = routing_loss
        
        try:
            classical_output = self._forward_classical_expert(x) * self.classical_scale
        except Exception as e:
            classical_output = torch.zeros_like(x)
        
        try:
            quantum_output = self.quantum_expert(x) * self.quantum_scale
        except Exception as e:
            quantum_output = torch.zeros_like(x)
        
        # 计算加权输出
        classical_weight = routing_weights[:, :, 0:1]
        quantum_weight = routing_weights[:, :, 1:2]
        
        combined_output = (classical_output * classical_weight + 
                          quantum_output * quantum_weight)
        
        return combined_output, routing_loss, phase, temperature

class EfficientLocalQuantumAttention(nn.Module):
    """高效局部量子注意力"""
    def __init__(self, d_model, n_heads, n_qubits=4, window_size=16, q_device="default.qubit"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_qubits = n_qubits
        self.window_size = window_size
        
        # 全局注意力组件
        self.global_dim = d_model // 2
        self.global_q = nn.Linear(d_model, self.global_dim)
        self.global_k = nn.Linear(d_model, self.global_dim)
        self.global_v = nn.Linear(d_model, self.global_dim)
        
        # 局部量子处理器
        self.local_proj_in = nn.Linear(d_model, n_qubits)
        self.local_proj_out = nn.Linear(n_qubits, d_model // 4)
        
        # 量子电路
        self.quantum_processor = self._create_local_quantum_circuit()
        
        # 输出投影
        self.out_proj = nn.Linear(self.global_dim + d_model // 4, d_model)
        self.scale = nn.Parameter(torch.tensor(0.1))
    
    def _create_local_quantum_circuit(self):
        try:
            dev = qml.device("default.qubit", wires=self.n_qubits)
            
            @qml.qnode(dev, interface="torch", diff_method="backprop")
            def local_quantum_circuit(inputs, weights):
                if torch.is_complex(inputs):
                    inputs = inputs.real
                if torch.is_complex(weights):
                    weights = weights.real
                
                input_data = inputs[:self.n_qubits] if len(inputs) >= self.n_qubits else F.pad(inputs, (0, self.n_qubits - len(inputs)))
                qml.templates.AngleEmbedding(input_data, wires=range(self.n_qubits))
                
                for layer in range(2):
                    for i in range(self.n_qubits):
                        qml.RY(weights[layer, i, 0], wires=i)
                        qml.RZ(weights[layer, i, 1], wires=i)
                    
                    for i in range(self.n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                
                return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
            
            weight_shapes = {"weights": (2, self.n_qubits, 2)}
            return qml.qnn.TorchLayer(local_quantum_circuit, weight_shapes)
        except:
            # 如果量子电路创建失败，使用经典替代
            return nn.Linear(self.n_qubits, self.n_qubits)
    
    def forward(self, x, attention_mask=None):
        batch_size, seq_len, d_model = x.shape
        
        # 全局注意力
        q_global = self.global_q(x)
        k_global = self.global_k(x)
        v_global = self.global_v(x)
        
        q_global = q_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)
        k_global = k_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)
        v_global = v_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)
        
        scores = torch.matmul(q_global, k_global.transpose(-2, -1)) / math.sqrt(self.global_dim // self.n_heads)
        
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        global_output = torch.matmul(attn_weights, v_global)
        global_output = global_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.global_dim)
        
        # 局部量子处理
        local_outputs = []
        for i in range(0, seq_len, self.window_size):
            end_idx = min(i + self.window_size, seq_len)
            window = x[:, i:end_idx, :]
            window_summary = window.mean(dim=1)
            quantum_input = self.local_proj_in(window_summary)
            
            batch_quantum_outputs = []
            for b in range(batch_size):
                try:
                    input_tensor = quantum_input[b]
                    quantum_enhanced = self.quantum_processor(input_tensor)
                    
                    if torch.is_complex(quantum_enhanced):
                        quantum_enhanced = quantum_enhanced.real
                    
                    if not isinstance(quantum_enhanced, torch.Tensor):
                        quantum_enhanced = torch.tensor(quantum_enhanced, device=x.device, dtype=x.dtype)
                    
                    batch_quantum_outputs.append(quantum_enhanced)
                except Exception:
                    batch_quantum_outputs.append(quantum_input[b])
            
            window_quantum_output = torch.stack(batch_quantum_outputs)
            window_enhanced = self.local_proj_out(window_quantum_output)
            window_length = end_idx - i
            window_enhanced = window_enhanced.unsqueeze(1).expand(batch_size, window_length, -1)
            local_outputs.append(window_enhanced)
        
        local_enhanced = torch.cat(local_outputs, dim=1)
        combined_features = torch.cat([global_output, local_enhanced], dim=-1)
        final_output = self.out_proj(combined_features)
        
        return final_output

class HybridQuantumLayer(nn.Module):
    """混合量子层 - 修复输出格式问题"""
    def __init__(self, original_layer, d_model, n_heads,
                 quantize_attention=False, quantize_ffn=False,
                 n_qubits_attention=8, n_qubits_ffn=8, q_device="default.qubit",
                 layer_type="normal"):
        super().__init__()
        
        self.quantize_attention = quantize_attention
        self.quantize_ffn = quantize_ffn
        self.layer_type = layer_type
        self.d_model = d_model
        self.n_heads = n_heads
        
        # 保持层归一化
        for attr in ['self_attn_layer_norm', 'final_layer_norm', 'input_layernorm', 'post_attention_layernorm']:
            if hasattr(original_layer, attr):
                setattr(self, attr, getattr(original_layer, attr))
        
        # 注意力处理
        if quantize_attention:
            self.attention = EfficientLocalQuantumAttention(
                d_model=d_model,
                n_heads=n_heads,
                n_qubits=n_qubits_attention,
                window_size=16,
                q_device=q_device
            )
        else:
            if hasattr(original_layer, 'self_attn'):
                self.attention = original_layer.self_attn
            elif hasattr(original_layer, 'attn'):
                self.attention = original_layer.attn
        
        # FFN/MoE处理
        if layer_type == "moe":
            original_ffn_components = {}
            
            if hasattr(original_layer, 'mlp'):
                mlp = original_layer.mlp
                for attr_name in ['gate_proj', 'up_proj', 'down_proj', 'act_fn']:
                    if hasattr(mlp, attr_name):
                        original_ffn_components[attr_name] = getattr(mlp, attr_name)
            else:
                for attr_name in ['fc1', 'fc2', 'activation_fn']:
                    if hasattr(original_layer, attr_name):
                        original_ffn_components[attr_name] = getattr(original_layer, attr_name)
            
            if not original_ffn_components:
                original_ffn_components = {
                    'fc1': nn.Linear(d_model, d_model * 4),
                    'fc2': nn.Linear(d_model * 4, d_model),
                    'activation_fn': nn.GELU()
                }
            
            self.ffn = QuantumMoEFFN(
                original_ffn_components=original_ffn_components,
                d_model=d_model,
                n_qubits=n_qubits_ffn,
                q_device=q_device,
                total_training_steps=200000
            )
        elif quantize_ffn:
            self.ffn = QuantumFFN(
                d_model=d_model,
                n_qubits=n_qubits_ffn,
                q_device=q_device
            )
        else:
            # 保留经典FFN
            if hasattr(original_layer, 'mlp'):
                self.mlp = original_layer.mlp
            else:
                for attr in ['fc1', 'fc2', 'activation_fn']:
                    if hasattr(original_layer, attr):
                        setattr(self, attr, getattr(original_layer, attr))
        
        # 缩放参数
        self.attn_scale = nn.Parameter(torch.tensor(0.1)) if quantize_attention else None
        self.ffn_scale = nn.Parameter(torch.tensor(0.1)) if (quantize_ffn and layer_type != "moe") else None
    
    def forward(self, hidden_states, attention_mask=None, position_ids=None, 
                past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
        """修复后的forward方法，确保返回正确格式"""
        
        residual = hidden_states
        
        # 注意力层归一化
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        elif hasattr(self, 'self_attn_layer_norm'):
            hidden_states = self.self_attn_layer_norm(hidden_states)
        
        # 注意力计算
        attn_weights = None
        present_key_value = None
        
        if self.quantize_attention:
            try:
                attn_output = self.attention(hidden_states, attention_mask)
                hidden_states = residual + self.attn_scale * attn_output
            except Exception as e:
                print(f"量子注意力错误: {e}")
                hidden_states = residual
        else:
            try:
                # 处理标准注意力层
                attention_outputs = self.attention(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs
                )
                
                if isinstance(attention_outputs, tuple):
                    attn_output = attention_outputs[0]
                    if output_attentions:
                        attn_weights = attention_outputs[1]
                    if use_cache:
                        present_key_value = attention_outputs[-1]
                else:
                    attn_output = attention_outputs
                
                hidden_states = residual + attn_output
                
            except Exception as e:
                print(f"经典注意力错误: {e}")
                hidden_states = residual
        
        # FFN部分
        residual = hidden_states
        
        if hasattr(self, 'post_attention_layernorm'):
            hidden_states = self.post_attention_layernorm(hidden_states)
        elif hasattr(self, 'final_layer_norm'):
            hidden_states = self.final_layer_norm(hidden_states)
        
        # FFN计算
        if self.layer_type == "moe":
            try:
                ffn_output, _, _, _ = self.ffn(hidden_states, force_evaluation_mode=True)
                hidden_states = residual + ffn_output
            except Exception as e:
                print(f"MoE FFN错误: {e}")
                hidden_states = residual
        elif self.quantize_ffn:
            try:
                ffn_output = self.ffn(hidden_states)
                hidden_states = residual + self.ffn_scale * ffn_output
            except Exception as e:
                print(f"量子FFN错误: {e}")
                hidden_states = residual
        else:
            try:
                if hasattr(self, 'mlp'):
                    ffn_output = self.mlp(hidden_states)
                else:
                    ffn_output = self.fc1(hidden_states)
                    if hasattr(self, 'activation_fn'):
                        ffn_output = self.activation_fn(ffn_output)
                    else:
                        ffn_output = F.gelu(ffn_output)
                    ffn_output = self.fc2(ffn_output)
                
                hidden_states = residual + ffn_output
            except Exception as e:
                print(f"经典FFN错误: {e}")
                hidden_states = residual
        
        # 构造标准返回格式
        outputs = (hidden_states,)
        
        if output_attentions:
            outputs += (attn_weights,)
        
        if use_cache:
            outputs += (present_key_value,)
        
        return outputs

class QuantumModelLoader:
    """量子模型加载器"""
    
    @staticmethod
    def load_quantum_model(model_path, device="auto"):
        """加载量子增强模型"""
        print(f"🔄 加载量子模型: {model_path}")
        
        # 设置设备
        if device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        
        print(f"使用设备: {device}")
        
        try:
            # 加载配置
            config = AutoConfig.from_pretrained(model_path)
            
            # 加载分词器
            if 'llama' in model_path.lower():
                from transformers import LlamaTokenizer
                tokenizer = LlamaTokenizer.from_pretrained(model_path)
            elif 'opt' in model_path.lower():
                from transformers import GPT2Tokenizer
                tokenizer = GPT2Tokenizer.from_pretrained(model_path)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # 加载基础模型
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                config=config,
                torch_dtype=torch.float32,
                device_map=None
            )
            
            # 检查是否有量子配置信息
            quantum_config = getattr(config, 'use_quantum', False)
            if quantum_config:
                print("🔧 检测到量子配置，重建量子层...")
                QuantumModelLoader._rebuild_quantum_layers(model, config)
            
            model = model.to(device)
            model.eval()
            
            print("✅ 量子模型加载成功")
            return model, tokenizer
            
        except Exception as e:
            print(f"❌ 量子模型加载失败: {e}")
            print("🔄 尝试作为标准模型加载...")
            
            # 回退到标准模型加载
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                device_map="auto" if device.type == "cuda" else None,
            )
            
            return model, tokenizer
    
    @staticmethod
    def _rebuild_quantum_layers(model, config):
        """重建量子层"""
        try:
            # 获取模型参数
            if hasattr(config, 'hidden_size') and hasattr(model.model, 'layers'):
                # LLaMA
                d_model = config.hidden_size
                n_heads = config.num_attention_heads
                layers = model.model.layers
            elif hasattr(config, 'hidden_size') and hasattr(model.model, 'decoder'):
                # OPT
                d_model = config.hidden_size
                n_heads = config.num_attention_heads
                layers = model.model.decoder.layers
            else:
                print("⚠️ 未识别的模型架构，跳过量子层重建")
                return
            
            # 获取量子配置
            quantum_ffn_layers = getattr(config, 'quantum_ffn_layers', [])
            quantum_attention_layers = getattr(config, 'quantum_attention_layers', [])
            use_quantum_moe = getattr(config, 'use_quantum_moe', False)
            n_qubits = getattr(config, 'n_qubits', 8)
            q_device = getattr(config, 'q_device', 'default.qubit')
            
            print(f"重建 {len(layers)} 层中的量子组件...")
            
            for layer_idx in range(len(layers)):
                original_layer = layers[layer_idx]
                
                should_quantize_attention = layer_idx in quantum_attention_layers
                should_quantize_ffn = layer_idx in quantum_ffn_layers
                layer_type = "moe" if use_quantum_moe and (should_quantize_ffn or should_quantize_attention) else "normal"
                
                if should_quantize_attention or should_quantize_ffn or layer_type == "moe":
                    print(f"  重建第{layer_idx}层: 注意力={'量子' if should_quantize_attention else '经典'}, FFN={'MoE' if layer_type=='moe' else ('量子' if should_quantize_ffn else '经典')}")
                    
                    hybrid_layer = HybridQuantumLayer(
                        original_layer=original_layer,
                        d_model=d_model,
                        n_heads=n_heads,
                        quantize_attention=should_quantize_attention,
                        quantize_ffn=should_quantize_ffn,
                        n_qubits_attention=4,
                        n_qubits_ffn=n_qubits,
                        q_device=q_device,
                        layer_type=layer_type
                    )
                    
                    layers[layer_idx] = hybrid_layer
            
            print("✅ 量子层重建完成")
            
        except Exception as e:
            print(f"❌ 量子层重建失败: {e}")

class QuantumHellaSwagEvaluator:
    """量子模型HellaSwag评估器 - 修复概率计算问题"""
    
    def __init__(self, model_path, device="auto"):
        """初始化评估器"""
        self.model_path = model_path
        
        # 加载量子模型
        self.model, self.tokenizer = QuantumModelLoader.load_quantum_model(model_path, device)
        
        self.device = next(self.model.parameters()).device
        print(f"模型设备: {self.device}")
    
    def load_hellaswag_dataset(self, split="validation"):
        """加载HellaSwag数据集"""
        print(f"Loading HellaSwag {split} dataset...")
        try:
            dataset = load_dataset("hellaswag", split=split)
            print(f"Loaded {len(dataset)} samples")
            return dataset
        except Exception as e:
            print(f"加载HellaSwag数据集失败: {e}")
            return None
    
    def get_choice_probability(self, context, choice):
        """计算给定上下文和选择的概率 - 修复版本"""
        full_text = context + " " + choice
        
        # Tokenize
        context_tokens = self.tokenizer.encode(context, add_special_tokens=True)
        full_tokens = self.tokenizer.encode(full_text, add_special_tokens=True)
        
        # 获取choice部分的token
        choice_tokens = full_tokens[len(context_tokens)-1:]
        
        if len(choice_tokens) == 0:
            return float('-inf')
        
        # 转换为tensor
        input_ids = torch.tensor([full_tokens]).to(self.device)
        
        with torch.no_grad():
            try:
                # 修复：正确处理模型输出
                outputs = self.model(input_ids, use_cache=False)
                
                # 确保获取正确的logits
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits
                elif isinstance(outputs, tuple) and len(outputs) > 0:
                    # 如果返回的是元组，通常第一个是logits或包含logits的对象
                    if hasattr(outputs[0], 'logits'):
                        logits = outputs[0].logits
                    else:
                        logits = outputs[0]  # 假设第一个就是logits
                else:
                    print(f"意外的输出格式: {type(outputs)}")
                    return float('-inf')
                
                # 确保logits是正确的形状 [batch_size, seq_len, vocab_size]
                if logits.dim() == 3:
                    logits = logits[0]  # 取第一个batch
                elif logits.dim() != 2:
                    print(f"意外的logits形状: {logits.shape}")
                    return float('-inf')
                
                # 计算choice部分的平均log概率
                choice_start_idx = len(context_tokens) - 1
                choice_end_idx = choice_start_idx + len(choice_tokens)
                
                # 确保索引不越界
                if choice_end_idx > logits.shape[0]:
                    print(f"索引越界: choice_end_idx={choice_end_idx}, logits.shape[0]={logits.shape[0]}")
                    return float('-inf')
                
                choice_logits = logits[choice_start_idx:choice_end_idx]
                choice_token_ids = torch.tensor(choice_tokens).to(self.device)
                
                # 计算每个token的log概率
                log_probs = F.log_softmax(choice_logits, dim=-1)
                token_log_probs = log_probs.gather(1, choice_token_ids.unsqueeze(1)).squeeze(1)
                
                # 返回平均log概率
                avg_log_prob = token_log_probs.mean().item()
                
                return avg_log_prob
                
            except Exception as e:
                print(f"计算概率时出错: {e}")
                import traceback
                traceback.print_exc()
                return float('-inf')
    
    def evaluate_sample(self, sample):
        """评估单个样本"""
        context = sample['ctx']
        choices = [sample['ctx'] + " " + ending for ending in sample['endings']]
        
        # 计算每个选择的概率
        choice_probs = []
        for choice in choices:
            prob = self.get_choice_probability(sample['ctx'], choice.replace(sample['ctx'] + " ", ""))
            choice_probs.append(prob)
        
        # 返回概率最高的选择
        predicted_choice = np.argmax(choice_probs)
        return predicted_choice, choice_probs
    
    def evaluate_dataset(self, dataset, max_samples=None):
        """评估整个数据集"""
        if dataset is None:
            print("❌ 数据集为空，无法评估")
            return {"accuracy": 0, "correct": 0, "total": 0, "results": []}
        
        if max_samples is not None:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        correct = 0
        total = 0
        results = []
        
        print(f"Evaluating {len(dataset)} samples...")
        
        for i, sample in enumerate(tqdm(dataset)):
            try:
                predicted_choice, choice_probs = self.evaluate_sample(sample)
                true_choice = int(sample['label'])
                
                is_correct = predicted_choice == true_choice
                if is_correct:
                    correct += 1
                total += 1
                
                # 保存详细结果
                result = {
                    'id': i,
                    'context': sample['ctx'],
                    'endings': sample['endings'],
                    'true_label': true_choice,
                    'predicted_label': predicted_choice,
                    'choice_probs': choice_probs,
                    'correct': is_correct
                }
                results.append(result)
                
                # 每100个样本输出一次中间结果
                if (i + 1) % 100 == 0:
                    current_acc = correct / total
                    print(f"Progress: {i+1}/{len(dataset)}, Current Accuracy: {current_acc:.4f}")
                    
            except Exception as e:
                print(f"Error processing sample {i}: {str(e)}")
                continue
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'results': results
        }
    
    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # 检查量子组件
        quantum_layers = 0
        moe_layers = 0
        
        # 根据模型架构获取layers
        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        else:
            layers = []
        
        for layer in layers:
            if hasattr(layer, 'quantize_attention') or hasattr(layer, 'quantize_ffn'):
                quantum_layers += 1
            if hasattr(layer, 'layer_type') and layer.layer_type == "moe":
                moe_layers += 1
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'total_layers': len(layers),
            'quantum_layers': quantum_layers,
            'moe_layers': moe_layers,
            'device': str(self.device)
        }
    
    def save_results(self, results, output_file):
        """保存评估结果"""
        print(f"Saving results to {output_file}...")
        
        # 添加模型信息
        results['model_info'] = self.get_model_info()
        results['model_path'] = self.model_path
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print("Results saved successfully!")

def main():
    parser = argparse.ArgumentParser(description='Evaluate Quantum Enhanced Model on HellaSwag dataset')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the quantum enhanced model')
    parser.add_argument('--split', type=str, default='validation', help='Dataset split to evaluate')
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of samples to evaluate')
    parser.add_argument('--output_file', type=str, default='quantum_hellaswag_results.json', help='Output file for results')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    print("🌟 量子增强模型 HellaSwag 评估器")
    print("=" * 50)
    
    try:
        # 创建评估器
        evaluator = QuantumHellaSwagEvaluator(args.model_path, args.device)
        
        # 显示模型信息
        model_info = evaluator.get_model_info()
        print(f"\n📊 模型信息:")
        print(f"  总参数: {model_info['total_parameters']:,}")
        print(f"  可训练参数: {model_info['trainable_parameters']:,}")
        print(f"  总层数: {model_info['total_layers']}")
        print(f"  量子层数: {model_info['quantum_layers']}")
        print(f"  MoE层数: {model_info['moe_layers']}")
        print(f"  设备: {model_info['device']}")
        
        # 加载数据集
        dataset = evaluator.load_hellaswag_dataset(args.split)
        
        if dataset is None:
            print("❌ 无法加载数据集，评估终止")
            return
        
        # 评估
        print(f"\n🔄 开始评估...")
        results = evaluator.evaluate_dataset(dataset, args.max_samples)
        
        # 输出结果
        print("\n" + "="*50)
        print("🎯 评估结果")
        print("="*50)
        print(f"模型路径: {args.model_path}")
        print(f"数据集: HellaSwag ({args.split})")
        print(f"总样本数: {results['total']}")
        print(f"正确预测: {results['correct']}")
        print(f"准确率: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
        print(f"量子层数: {model_info['quantum_layers']}")
        print(f"MoE层数: {model_info['moe_layers']}")
        print("="*50)
        
        # 保存详细结果
        evaluator.save_results(results, args.output_file)
        
        # 保存简要统计
        stats_file = args.output_file.replace('.json', '_stats.txt')
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write(f"量子增强模型 HellaSwag 评估结果\n")
            f.write(f"{'='*50}\n")
            f.write(f"模型路径: {args.model_path}\n")
            f.write(f"数据集: HellaSwag ({args.split})\n")
            f.write(f"总样本数: {results['total']}\n")
            f.write(f"正确预测: {results['correct']}\n")
            f.write(f"准确率: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n")
            f.write(f"总参数: {model_info['total_parameters']:,}\n")
            f.write(f"量子层数: {model_info['quantum_layers']}\n")
            f.write(f"MoE层数: {model_info['moe_layers']}\n")
            f.write(f"设备: {model_info['device']}\n")
        
        print(f"\n📁 统计信息已保存到: {stats_file}")
        
    except Exception as e:
        print(f"\n❌ 评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()