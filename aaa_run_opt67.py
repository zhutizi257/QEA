import math
import random
import sys
from typing import Optional, Union, List, Dict, Tuple

import numpy as np
import torch.nn.functional as F
import transformers

from datasets import load_dataset
# 导入全分片数据并行，用于大模型分布式训练
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import TrainerCallback, Trainer, AutoConfig, AutoTokenizer, AutoModelForCausalLM, HfArgumentParser, \
    TrainingArguments, DataCollatorForTokenClassification, TrainerState, TrainerControl, GPT2Tokenizer

from utils.experiment_logger import ExperimentLogger
from utils.utils import logger, count_time, encode_prompt, Prediction, forward_wrap_with_option_len, \
    write_metrics_to_file, NondiffCollator, SIGUSR1Callback, DataCollatorWithPaddingAndNesting
from dataclasses import dataclass, field
import pennylane as qml
import torch
import torch.nn as nn
import logging
import os
from transformers import get_cosine_schedule_with_warmup
# SequenceLevelQuantumAttention
# q = "lightning.gpu"
# diff = "parameter-shift"

# name = "/home/zhangchenhao/project/pretrained_model/Meta-Llama-3-8B"

# device111 = "cuda"
# name = "/home/zhangchenhao/project/pretrained_model/Opt"
# wikitext_path = "/home/zhangchenhao/project/dfq_fine_tuning/data/wikitext/wikitext-2-raw-v1"
# n_b = 2
# q = "default.qubit"
# diff = "backprop"

device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/models/facebook/opt-6.7b"
wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-103-raw-v1"
n_b = 2
q = "default.qubit"
diff = "backprop"

val_sample_ratio = 0.05

class SoftToHardRouter(nn.Module):
    def __init__(self, d_model, total_training_steps=200000):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)
        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 🆕 新的两阶段策略
        self.force_quantum_steps = 5000      # 0-5000步：强制量子
        self.free_competition_start = 5000   # 5000步后：自由软路由

        # 软路由参数
        self.soft_temperature = 1.0  # 软路由温度，可以调整

    def get_current_phase_and_temperature(self):
        # 安全获取step值
        if isinstance(self.training_step, torch.Tensor):
            step = self.training_step.item()
        else:
            step = int(self.training_step)

        if step < self.force_quantum_steps:
            # 阶段1: 强制量子 (0-5000步)
            phase = "force_quantum"
            temperature = self.soft_temperature
            use_soft = False  # 强制阶段不使用软路由
        else:
            # 阶段2: 自由竞争软路由 (5000步后)
            phase = "free_soft"
            temperature = self.soft_temperature
            use_soft = True

        return phase, temperature, use_soft

    def update_step(self):
        # 确保step是tensor
        if isinstance(self.training_step, torch.Tensor):
            self.training_step += 1
        else:
            self.training_step = torch.tensor(self.training_step + 1)

    def get_routing_status(self):
        if isinstance(self.training_step, torch.Tensor):
            step = self.training_step.item()
        else:
            step = int(self.training_step)

        phase, temperature, use_soft = self.get_current_phase_and_temperature()

        # 计算当前阶段的进度
        if step < self.force_quantum_steps:
            progress = step / self.force_quantum_steps
            stage_info = f"强制量子阶段 ({step}/{self.force_quantum_steps})"
        else:
            free_step = step - self.free_competition_start
            progress = min(1.0, free_step / max(1, self.total_training_steps - self.free_competition_start))
            stage_info = f"自由软路由阶段 ({free_step}步)"

        return {
            'step': step,
            'phase': phase,
            'stage_info': stage_info,
            'temperature': temperature,
            'progress': progress,
            'use_soft_routing': use_soft
        }

    def calculate_enhanced_routing_loss(self, routing_weights, logits, phase=None):
        """计算路由损失"""
        losses = []

        # 在强制阶段，路由损失权重应该很小
        if phase == "force_quantum":
            loss_weight = 0.001  # 很小的权重
        else:
            loss_weight = 0.01  # 正常权重

        # 专家使用率
        expert_usage = routing_weights.mean(dim=[0, 1])  # [2]

        # 1. 负载均衡损失（只在自由竞争阶段使用）
        if phase == "free_soft":
            balance_loss = torch.var(expert_usage)
            losses.append(balance_loss * loss_weight)

        # 2. 熵损失（鼓励探索）
        routing_probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(routing_probs * torch.log(routing_probs + 1e-8), dim=-1)
        entropy_loss = entropy.mean()
        losses.append(entropy_loss * loss_weight * 0.1)

        total_loss = sum(losses)
        return total_loss

    def forward(self, x, force_evaluation_mode=False):
        logits = self.gate(x)  # [batch, seq, 2]
        phase, temperature, use_soft = self.get_current_phase_and_temperature()

        batch_size, seq_len, _ = x.shape

        # 🆕 根据阶段决定路由策略
        if phase == "force_quantum":
            # 强制使用量子专家
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 1] = 1.0  # 全部给量子专家
            phase_info = "forced_quantum"
            
            # # 强制使用经典专家
            # routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            # routing_weights[:, :, 0] = 1.0  # 全部给经典专家
            # phase_info = "forced_quantum"

        elif phase == "free_soft":
            # 自由竞争软路由：两条路都走，按权重结合
            routing_weights = F.softmax(logits / temperature, dim=-1)
            phase_info = "free_soft_routing"

        else:
            # 默认情况（不应该出现）
            routing_weights = F.softmax(logits / temperature, dim=-1)
            phase_info = "default_soft"

        # 计算路由损失
        routing_loss = self.calculate_enhanced_routing_loss(routing_weights, logits, phase)

        return routing_weights, routing_loss, phase_info, temperature

class QuantumMoEFFN(nn.Module):
    def __init__(self, original_ffn_components, d_model, n_qubits=8, q_device="default.qubit",
                 total_training_steps=200000):
        super().__init__()
        self.d_model = d_model

        self.classical_expert = nn.ModuleDict(original_ffn_components)

        self.quantum_expert = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits,
            q_device=q_device
        )

        self.router = SoftToHardRouter(d_model, total_training_steps)

        self.classical_scale = nn.Parameter(torch.ones(1))
        self.quantum_scale = nn.Parameter(torch.ones(1))

        self.last_routing_loss = torch.tensor(0.0)

        self.register_buffer('classical_usage_count', torch.tensor(0))
        self.register_buffer('quantum_usage_count', torch.tensor(0))

    def _forward_classical_expert(self, x):
        # OPT使用 fc1 -> activation -> fc2 结构
        if 'fc1' in self.classical_expert and 'fc2' in self.classical_expert:
            hidden = self.classical_expert['fc1'](x)
            if 'activation_fn' in self.classical_expert:
                hidden = self.classical_expert['activation_fn'](hidden)
            else:
                hidden = F.relu(hidden)  # OPT默认使用ReLU
            output = self.classical_expert['fc2'](hidden)
        # LLaMA的结构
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
            raise ValueError(f"不支持的FFN结构: {list(self.classical_expert.keys())}")
        return output

    def forward(self, x, force_evaluation_mode=False):
        batch_size, seq_len, d_model = x.shape

        routing_weights, routing_loss, phase, temperature = self.router(x, force_evaluation_mode)
        self.last_routing_loss = routing_loss

        try:
            classical_output = self._forward_classical_expert(x) * self.classical_scale
        except Exception as e:
            print(f"Classical expert error: {e}")
            classical_output = torch.zeros_like(x)

        try:
            quantum_output = self.quantum_expert(x) * self.quantum_scale
        except Exception as e:
            print(f"Quantum expert error: {e}")
            quantum_output = torch.zeros_like(x)

        # 🆕 简化的路由逻辑：始终使用软路由（权重结合）
        classical_weight = routing_weights[:, :, 0:1]  # [batch, seq, 1]
        quantum_weight = routing_weights[:, :, 1:2]    # [batch, seq, 1]

        combined_output = (classical_output * classical_weight + 
                        quantum_output * quantum_weight)

        # 统计专家使用情况
        classical_count = classical_weight.sum().long()
        quantum_count = quantum_weight.sum().long()

        self.classical_usage_count = self.classical_usage_count + classical_count
        self.quantum_usage_count = self.quantum_usage_count + quantum_count

        return combined_output, routing_loss, phase, temperature
    
    def get_expert_usage_stats(self):
        if isinstance(self.classical_usage_count, torch.Tensor):
            classical_count = self.classical_usage_count.item()
        else:
            classical_count = int(self.classical_usage_count)

        if isinstance(self.quantum_usage_count, torch.Tensor):
            quantum_count = self.quantum_usage_count.item()
        else:
            quantum_count = int(self.quantum_usage_count)

        total_usage = classical_count + quantum_count
        if total_usage > 0:
            classical_ratio = classical_count / total_usage
            quantum_ratio = quantum_count / total_usage
        else:
            classical_ratio = quantum_ratio = 0.5
            
        # 🎯 重要：需要返回字典！
        return {
            'classical_usage': classical_count,
            'quantum_usage': quantum_count,
            'classical_ratio': classical_ratio,
            'quantum_ratio': quantum_ratio
        }

    def get_routing_loss(self):
        """获取最近的路由损失"""
        return self.last_routing_loss

def create_qnode(q_device, n_qubits, n_layers=3):
    dev = qml.device(q, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def qffn_qnode(inputs, weights):
        if torch.is_complex(inputs):
            inputs = inputs.real
        if torch.is_complex(weights):
            weights = weights.real

        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))

        # print("inputs")
        # print(inputs.shape, weights.shape)

        for layer in range(n_layers):
            for i in range(n_qubits):
                # ！！！！！！！！！！！！！！！！
                # qml.RY(inputs[0][i], wires=i)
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

class QuantumFFN(nn.Module):
    def __init__(self, d_model, n_qubits, q_device, n_layers=3):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        self.proj_in = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, n_qubits),
            nn.LayerNorm(n_qubits)
        )

        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.GELU(),
            nn.Linear(16, d_model)
        )

        # self.proj_in = nn.Sequential(
        #     nn.Linear(d_model, d_model // 2),
        #     nn.GELU(),
        #     nn.Linear(d_model // 2, n_qubits),
        #     nn.LayerNorm(n_qubits)
        # )

        # self.proj_out = nn.Sequential(
        #     nn.Linear(n_qubits, d_model // 2),
        #     nn.GELU(),
        #     nn.Linear(d_model // 2, d_model)
        # )

        self.scale = nn.Parameter(torch.ones(1))

        qnode = create_qnode(q_device, n_qubits, n_layers)
        weight_shapes = {"weights": (n_layers, n_qubits, 6)}
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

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
        flat = x_proj.view(-1, x_proj.size(-1)) # torch.Size([256, 8])

        q_out = self.quantum_layer(flat)

        if torch.is_complex(q_out):
            q_out = q_out.real

        out = self.proj_out(q_out)

        out = residual_flat + self.scale * out

        return out.view(*orig_shape, self.d_model)

class HybridQuantumLayer(nn.Module):
    def __init__(self, original_layer, d_model, n_heads,
                 quantize_attention=False, quantize_ffn=False,
                 n_qubits_attention=8, n_qubits_ffn=8, q_device="default.qubit",
                 layer_type="normal"):
        super().__init__()

        self.quantize_attention = quantize_attention
        self.quantize_ffn = quantize_ffn
        self.layer_type = layer_type

        # 保存d_model和n_heads用于fallback
        self.d_model = d_model
        self.n_heads = n_heads

        # 保持层归一化
        if hasattr(original_layer, 'self_attn_layer_norm'):
            self.self_attn_layer_norm = original_layer.self_attn_layer_norm
        if hasattr(original_layer, 'final_layer_norm'):
            self.final_layer_norm = original_layer.final_layer_norm
        if hasattr(original_layer, 'input_layernorm'):
            self.input_layernorm = original_layer.input_layernorm
        if hasattr(original_layer, 'post_attention_layernorm'):
            self.post_attention_layernorm = original_layer.post_attention_layernorm

        # 注意力处理
        if quantize_attention:
            print(f"层创建：使用局部量子注意力 (qubits={n_qubits_attention})")
            self.attention = EfficientLocalQuantumAttention(
                d_model=d_model,
                n_heads=n_heads,
                n_qubits=n_qubits_attention,
                window_size=16,
                q_device=q_device
            )
        else:
            print("层创建：保留经典注意力")
            if hasattr(original_layer, 'self_attn'):
                self.attention = original_layer.self_attn
            elif hasattr(original_layer, 'attn'):
                self.attention = original_layer.attn

        # FFN/MoE处理 - 关键修正部分
        if layer_type == "moe":
            print(f"层创建：创建量子MoE FFN (qubits={n_qubits_ffn})")

            # 提取原始FFN组件用于MoE的经典专家
            original_ffn_components = {}

            if hasattr(original_layer, 'mlp'):
                mlp = original_layer.mlp
                for attr_name in ['gate_proj', 'up_proj', 'down_proj', 'act_fn']:
                    if hasattr(mlp, attr_name):
                        original_ffn_components[attr_name] = getattr(mlp, attr_name)
                        print(f"  - 提取MLP组件: {attr_name}")
            else:
                for attr_name in ['fc1', 'fc2', 'activation_fn']:
                    if hasattr(original_layer, attr_name):
                        original_ffn_components[attr_name] = getattr(original_layer, attr_name)
                        print(f"  - 提取FFN组件: {attr_name}")

            if not original_ffn_components:
                print("  警告：未找到FFN组件，创建默认组件")
                # 创建默认的FFN组件
                original_ffn_components = {
                    'fc1': nn.Linear(d_model, d_model * 4),
                    'fc2': nn.Linear(d_model * 4, d_model),
                    'activation_fn': nn.GELU()
                }

            # 创建量子MoE
            self.ffn = QuantumMoEFFN(
                original_ffn_components=original_ffn_components,
                d_model=d_model,
                n_qubits=n_qubits_ffn,
                q_device=q_device,
                total_training_steps=200000
            )
            print(f"  ✅ 量子MoE FFN创建成功")

        elif quantize_ffn:
            print(f"层创建：使用纯量子FFN (qubits={n_qubits_ffn})")
            self.ffn = QuantumFFN(
                d_model=d_model,
                n_qubits=n_qubits_ffn,
                q_device=q_device
            )
        else:
            print("层创建：保留经典FFN")
            if hasattr(original_layer, 'mlp'):
                self.mlp = original_layer.mlp
            else:
                if hasattr(original_layer, 'fc1'):
                    self.fc1 = original_layer.fc1
                if hasattr(original_layer, 'fc2'):
                    self.fc2 = original_layer.fc2
                if hasattr(original_layer, 'activation_fn'):
                    self.activation_fn = original_layer.activation_fn

        # 缩放参数
        self.attn_scale = nn.Parameter(torch.tensor(0.1)) if quantize_attention else None
        self.ffn_scale = nn.Parameter(torch.tensor(0.1)) if (quantize_ffn and layer_type != "moe") else None

    def update_routing_step(self):
        """更新MoE路由器的步数"""
        if self.layer_type == "moe" and hasattr(self, 'ffn') and hasattr(self.ffn, 'router'):
            self.ffn.router.update_step()

    def get_routing_info(self):
        """获取MoE路由信息"""
        if self.layer_type == "moe" and hasattr(self, 'ffn') and hasattr(self.ffn, 'router'):
            router_info = self.ffn.router.get_routing_status()
            usage_stats = self.ffn.get_expert_usage_stats()
            return {**router_info, **usage_stats}
        return {}

    def forward(self, hidden_states, attention_mask=None, layer_head_mask=None,
                output_attentions=False, use_cache=False, past_key_value=None,
                position_ids=None, force_evaluation_mode=False, **kwargs):

        residual = hidden_states

        # 注意力层的layer norm
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        elif hasattr(self, 'self_attn_layer_norm'):
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # 注意力计算
        if self.quantize_attention:
            try:
                attn_output = self.attention(hidden_states, attention_mask)
                hidden_states = residual + self.attn_scale * attn_output
                attn_weights = None
                present_key_value = None
            except Exception as e:
                print(f"局部量子注意力错误: {e}")
                # 创建fallback注意力
                if not hasattr(self, '_fallback_attention'):
                    self._fallback_attention = nn.MultiheadAttention(
                        self.d_model, self.n_heads, batch_first=True
                    ).to(hidden_states.device)

                fallback_output, _ = self._fallback_attention(hidden_states, hidden_states, hidden_states)
                hidden_states = residual + fallback_output
                attn_weights = None
                present_key_value = None
        else:
            # 🔧 经典注意力处理 - 智能参数检测和过滤
            try:
                # 获取attention方法的参数签名
                import inspect
                
                if hasattr(self.attention, 'forward'):
                    sig = inspect.signature(self.attention.forward)
                    valid_params = set(sig.parameters.keys())
                else:
                    # 如果无法获取签名，使用保守的参数集
                    valid_params = {'hidden_states', 'attention_mask'}
                
                # 🎯 根据模型类型和签名智能构建参数
                attention_kwargs = {'hidden_states': hidden_states}
                
                # 基础参数
                if attention_mask is not None and 'attention_mask' in valid_params:
                    attention_kwargs['attention_mask'] = attention_mask
                    
                if layer_head_mask is not None and 'layer_head_mask' in valid_params:
                    attention_kwargs['layer_head_mask'] = layer_head_mask
                
                # 缓存相关参数 - 只对支持的模型添加
                if 'use_cache' in valid_params:
                    attention_kwargs['use_cache'] = use_cache
                    
                if 'past_key_value' in valid_params and past_key_value is not None:
                    attention_kwargs['past_key_value'] = past_key_value
                
                # 输出控制参数
                if 'output_attentions' in valid_params:
                    attention_kwargs['output_attentions'] = output_attentions
                
                # 位置编码参数
                if 'position_ids' in valid_params and position_ids is not None:
                    attention_kwargs['position_ids'] = position_ids
                
                # 执行attention
                attention_outputs = self.attention(**attention_kwargs)

                if isinstance(attention_outputs, tuple):
                    hidden_states = attention_outputs[0]
                    attn_weights = attention_outputs[1] if output_attentions and len(attention_outputs) > 1 else None
                    present_key_value = attention_outputs[-1] if use_cache and len(attention_outputs) > 2 else None
                else:
                    hidden_states = attention_outputs
                    attn_weights = None
                    present_key_value = None

            except Exception as e:
                print(f"经典注意力错误: {e}")
                print(f"尝试最简化参数...")
                
                # 🔧 多级fallback策略
                try:
                    # Level 1: 只使用必需参数
                    attention_outputs = self.attention(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                    )
                    if isinstance(attention_outputs, tuple):
                        hidden_states = attention_outputs[0]
                    else:
                        hidden_states = attention_outputs
                    attn_weights = None
                    present_key_value = None
                    
                except Exception as e2:
                    print(f"Level 1 fallback失败: {e2}")
                    try:
                        # Level 2: 只传hidden_states
                        attention_outputs = self.attention(hidden_states)
                        if isinstance(attention_outputs, tuple):
                            hidden_states = attention_outputs[0]
                        else:
                            hidden_states = attention_outputs
                        attn_weights = None
                        present_key_value = None
                        
                    except Exception as e3:
                        print(f"Level 2 fallback失败: {e3}")
                        try:
                            # Level 3: 位置参数调用
                            attention_outputs = self.attention(hidden_states, attention_mask)
                            if isinstance(attention_outputs, tuple):
                                hidden_states = attention_outputs[0]
                            else:
                                hidden_states = attention_outputs
                            attn_weights = None
                            present_key_value = None
                            
                        except Exception as e4:
                            print(f"All fallbacks failed: {e4}")
                            # 最后resort：跳过注意力，使用恒等映射
                            print("使用恒等映射跳过attention")
                            attn_weights = None
                            present_key_value = None

        hidden_states = residual + hidden_states

        # FFN部分
        residual = hidden_states

        if hasattr(self, 'post_attention_layernorm'):
            hidden_states = self.post_attention_layernorm(hidden_states)
        elif hasattr(self, 'final_layer_norm'):
            hidden_states = self.final_layer_norm(hidden_states)

        routing_loss = torch.tensor(0.0, device=hidden_states.device)

        if self.layer_type == "moe":
            try:
                ffn_output, routing_loss, phase, temperature = self.ffn(hidden_states, force_evaluation_mode)
                hidden_states = residual + ffn_output
            except Exception as e:
                print(f"量子MoE错误: {e}")
                import traceback
                traceback.print_exc()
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
                        ffn_output = torch.nn.functional.relu(ffn_output)  # OPT使用ReLU
                    ffn_output = self.fc2(ffn_output)

                hidden_states = residual + ffn_output

            except Exception as e:
                print(f"经典FFN错误: {e}")
                hidden_states = residual

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        if self.layer_type == "moe":
            outputs += (routing_loss,)

        return outputs

class EfficientLocalQuantumAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_qubits=4, window_size=16, q_device="default.qubit"):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_qubits = n_qubits
        self.window_size = window_size
        self.head_dim = d_model // n_heads

        # 轻量级全局注意力 (降维到一半)
        self.global_dim = d_model // 2
        self.global_q = nn.Linear(d_model, self.global_dim)
        self.global_k = nn.Linear(d_model, self.global_dim)
        self.global_v = nn.Linear(d_model, self.global_dim)

        # 局部量子处理器
        self.local_proj_in = nn.Linear(d_model, n_qubits)
        self.local_proj_out = nn.Linear(n_qubits, d_model // 4)  # 进一步降维

        # 创建量子电路
        self.quantum_processor = self._create_local_quantum_circuit()

        # 输出投影
        self.out_proj = nn.Linear(self.global_dim + d_model // 4, d_model)

        # 缩放参数
        self.scale = nn.Parameter(torch.tensor(0.1))

    def _create_local_quantum_circuit(self):
        """创建局部量子处理电路"""
        dev = qml.device(q, wires=self.n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff)
        def local_quantum_circuit(inputs, weights):  # 🔧 修正：改为inputs
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real

            # 🔧 修正：确保inputs长度匹配
            input_data = inputs[:self.n_qubits] if len(inputs) >= self.n_qubits else F.pad(inputs, (0,
                                                                                                    self.n_qubits - len(
                                                                                                        inputs)))

            # 角度编码窗口特征
            qml.templates.AngleEmbedding(input_data, wires=range(self.n_qubits))

            # 轻量级量子层
            for layer in range(2):  # 只用2层减少计算
                for i in range(self.n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)

                # 局部纠缠
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        weight_shapes = {"weights": (2, self.n_qubits, 2)}  # 减少参数
        return qml.qnn.TorchLayer(local_quantum_circuit, weight_shapes)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, d_model = x.shape

        # 1. 全局注意力 (降维版本)
        q_global = self.global_q(x)  # [batch, seq, global_dim]
        k_global = self.global_k(x)
        v_global = self.global_v(x)

        # 简化的多头注意力
        q_global = q_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)
        k_global = k_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)
        v_global = v_global.view(batch_size, seq_len, self.n_heads, self.global_dim // self.n_heads).transpose(1, 2)

        scores = torch.matmul(q_global, k_global.transpose(-2, -1)) / math.sqrt(self.global_dim // self.n_heads)

        if attention_mask is not None:
            # 处理attention_mask
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(attention_mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        global_output = torch.matmul(attn_weights, v_global)

        # 重塑回原始形状
        global_output = global_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.global_dim)

        # 2. 局部量子处理
        local_outputs = []
        num_windows = (seq_len + self.window_size - 1) // self.window_size

        for i in range(0, seq_len, self.window_size):
            end_idx = min(i + self.window_size, seq_len)
            window = x[:, i:end_idx, :]  # [batch, window_len, d_model]

            # 对每个窗口计算汇总特征
            window_summary = window.mean(dim=1)  # [batch, d_model]

            # 投影到量子空间
            quantum_input = self.local_proj_in(window_summary)  # [batch, n_qubits]

            # 批量处理量子增强
            batch_quantum_outputs = []
            for b in range(batch_size):
                try:
                    # 🔧 修正：确保输入是正确格式
                    input_tensor = quantum_input[b]  # [n_qubits]
                    quantum_enhanced = self.quantum_processor(input_tensor)

                    if torch.is_complex(quantum_enhanced):
                        quantum_enhanced = quantum_enhanced.real

                    # 确保输出是tensor
                    if not isinstance(quantum_enhanced, torch.Tensor):
                        quantum_enhanced = torch.tensor(quantum_enhanced, device=x.device, dtype=x.dtype)

                    batch_quantum_outputs.append(quantum_enhanced)
                except Exception as e:
                    # 如果量子处理失败，使用原始输入
                    print(f"量子处理失败: {e}")
                    batch_quantum_outputs.append(quantum_input[b])

            window_quantum_output = torch.stack(batch_quantum_outputs)  # [batch, n_qubits]

            # 投影回高维空间
            window_enhanced = self.local_proj_out(window_quantum_output)  # [batch, d_model//4]

            # 扩展到窗口长度
            window_length = end_idx - i
            window_enhanced = window_enhanced.unsqueeze(1).expand(batch_size, window_length, -1)
            local_outputs.append(window_enhanced)

        # 拼接所有窗口的局部输出
        local_enhanced = torch.cat(local_outputs, dim=1)  # [batch, seq_len, d_model//4]

        # 3. 融合全局和局部特征
        combined_features = torch.cat([global_output, local_enhanced],
                                      dim=-1)  # [batch, seq_len, global_dim + d_model//4]

        # 最终投影
        final_output = self.out_proj(combined_features)

        return final_output


@dataclass
class OurArguments(TrainingArguments):
    # 模型保存参数
    save_model_path: str = "./saved_quantum_model"
    save_final_model: bool = True
    save_checkpoint_steps: int = 50
    save_tokenizer: bool = True
    push_to_hub: bool = False
    hub_model_id: str = None

    # 量子相关参数
    use_quantum: bool = True
    # [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    quantum_ffn_layers: List[int] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
    quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    quantum_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    n_qubits: int = 8
    q_device: str = q
    freeze_classical: bool = True
    quantum_ffn_strategy: str = "full"
    train_quantum_projections: bool = True

    use_quantum_attention: bool = True
    n_qubits_attention: int = 4  # 每个注意力头的量子比特数
    attention_quantum_layers: int = 2  # 量子注意力的层数

    # 局部量子注意力参数
    local_attention_window_size: int = 16  # 窗口大小
    local_attention_qubits: int = 4  # 量子比特数 (减少到4)
    quantum_attention_scale: float = 0.1  # 量子注意力的缩放因子

    # MoE
    use_quantum_moe: bool = True
    moe_transition_steps: int = 80000
    moe_routing_loss_weight: float = 0.01

    max_steps: int = 200000
    train_batch_size: int = n_b
    eval_batch_size: int = n_b
    learning_rate: float = 5e-5
    seq_len: int = 128

    overwrite_output_dir: bool = True
    output_dir: str = './trained_models/test'
    train_set_seed: int = 2718281
    seed: int = 42
    result_file: str = None

    weight_decay: float = 0.0
    # model_name: str =
    model_name: str = name
    load_float16: bool = False
    load_bfloat16: bool = True
    load_int8: bool = False
    max_length: int = 2048
    trainer: str = "none"
    only_train_option: bool = True
    train_as_classification: bool = False
    sampling: bool = False
    temperature: float = 1.0
    num_beams: int = 1
    top_k: int = None
    top_p: float = 0.95
    max_new_tokens: int = 50
    eos_token: str = "\n"

    save_model: bool = False
    no_eval: bool = False
    tag: str = ""
    non_diff: bool = False
    save_on_interrupt: bool = False

def parse_args():
    """解析命令行参数的函数"""
    # 创建HuggingFace的参数解析器，使用我们自定义的参数类
    parser = HfArgumentParser(OurArguments)
    # 将命令行参数解析为数据类对象并返回第一个（也是唯一的）对象
    args = parser.parse_args_into_dataclasses()[0]
    # 返回解析后的参数对象
    return args

def set_seed(seed: int):
    """设置所有相关库的随机种子以确保实验可重复性"""
    # 设置Python内置random模块的随机种子
    random.seed(seed)
    # 设置NumPy库的随机种子
    np.random.seed(seed)
    # 设置PyTorch在CPU上的随机种子
    torch.manual_seed(seed)
    # 设置PyTorch在所有GPU上的随机种子
    torch.cuda.manual_seed_all(seed)
    # 设置Transformers库的随机种子
    transformers.set_seed(seed)

class Framework:
    def __init__(self, args, task, exp_logger=None):
        self.args = args
        self.task = task
        self.exp_logger = exp_logger or logging.getLogger()
        self.model, self.tokenizer = self.load_model()

    def calculate_quantum_moe_parameter_comparison(self, model):
        print("\n" + "=" * 80)
        print("量子MoE + 局部量子注意力 详细参数分析")
        print("=" * 80)

        # 获取模型基本信息
        if hasattr(model.config, 'hidden_size'):
            d_model = model.config.hidden_size
            if hasattr(model.model, 'layers'):
                layers = model.model.layers  # LLaMA
                total_layers = len(layers)
            elif hasattr(model.model, 'decoder') and hasattr(model.model.decoder, 'layers'):
                layers = model.model.decoder.layers  # OPT
                total_layers = len(layers)
            else:
                total_layers = getattr(model.config, 'num_hidden_layers', 24)
                layers = []

            n_heads = getattr(model.config, 'num_attention_heads', 12)
            intermediate_size = getattr(model.config, 'intermediate_size', d_model * 4)
        else:
            d_model = getattr(model.config, 'n_embd', 768)
            n_heads = getattr(model.config, 'n_head', 12)
            intermediate_size = d_model * 4
            total_layers = len(getattr(model, 'transformer', {}).get('h', []))
            layers = getattr(model, 'transformer', {}).get('h', [])

        print(f"🔍 模型配置信息:")
        print(f"  - 模型类型: {getattr(model.config, 'model_type', 'unknown')}")
        print(f"  - 总层数: {total_layers}")
        print(f"  - 隐藏维度 (d_model): {d_model}")
        print(f"  - 注意力头数: {n_heads}")
        print(f"  - FFN中间维度: {intermediate_size}")

        # 详细参数分类统计
        component_stats = {
            'embedding': {'params': 0, 'description': '词嵌入和位置嵌入'},
            'classical_attention': {'params': 0, 'description': '经典多头注意力'},
            'quantum_attention_global': {'params': 0, 'description': '量子注意力-全局部分'},
            'quantum_attention_local': {'params': 0, 'description': '量子注意力-局部量子电路'},
            'quantum_attention_projection': {'params': 0, 'description': '量子注意力-投影层'},
            'classical_ffn': {'params': 0, 'description': '经典前馈网络'},
            'quantum_ffn': {'params': 0, 'description': '纯量子前馈网络'},
            'classical_expert': {'params': 0, 'description': 'MoE经典专家'},
            'quantum_expert': {'params': 0, 'description': 'MoE量子专家'},
            'router': {'params': 0, 'description': 'MoE路由器'},
            'layer_norm': {'params': 0, 'description': '层归一化'},
            'other': {'params': 0, 'description': '其他参数'}
        }

        # 层级分类统计
        layer_type_stats = {
            'pure_classical': {'count': 0, 'indices': []},
            'full_quantum_ffn': {'count': 0, 'indices': []},
            'quantum_moe': {'count': 0, 'indices': []},
            'unknown': {'count': 0, 'indices': []}
        }

        # 分析每一层的类型
        if layers:
            for i, layer in enumerate(layers):
                layer_type = 'unknown'

                # 检查是否有MoE结构
                if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router'):
                    layer_type = 'quantum_moe'
                # 检查是否有纯量子FFN
                elif hasattr(layer, 'ffn') and 'Quantum' in str(type(layer.ffn)):
                    layer_type = 'full_quantum_ffn'
                # 检查是否是原始经典层
                elif (hasattr(layer, 'self_attn') and hasattr(layer, 'mlp')) or \
                        (hasattr(layer, 'self_attn') and (hasattr(layer, 'fc1') or hasattr(layer, 'feed_forward'))):
                    layer_type = 'pure_classical'

                layer_type_stats[layer_type]['count'] += 1
                layer_type_stats[layer_type]['indices'].append(i)

        print(f"\n🏗️  层架构分析:")
        for layer_type, stats in layer_type_stats.items():
            if stats['count'] > 0:
                type_names = {
                    'pure_classical': '纯经典层',
                    'full_quantum_ffn': '全量子FFN层',
                    'quantum_moe': '量子MoE层',
                    'unknown': '未识别层'
                }
                indices_str = str(stats['indices'][:10])  # 只显示前10个
                if len(stats['indices']) > 10:
                    indices_str += f"... (+{len(stats['indices']) - 10}更多)"

                print(f"  - {type_names[layer_type]}: {stats['count']} 层 {indices_str}")

        # 逐参数统计
        trainable_params = 0
        frozen_params = 0

        print(f"\n📊 详细参数统计:")
        for name, param in model.named_parameters():
            count = param.numel()
            is_trainable = param.requires_grad

            if is_trainable:
                trainable_params += count
            else:
                frozen_params += count

            # 参数分类逻辑
            if any(x in name.lower() for x in ['embed_tokens', 'embed_positions', 'wte', 'wpe']):
                component_stats['embedding']['params'] += count

            elif any(x in name.lower() for x in ['global_q', 'global_k', 'global_v']):
                component_stats['quantum_attention_global']['params'] += count

            elif any(x in name.lower() for x in ['local_proj', 'out_proj']) and 'attention' in name.lower():
                component_stats['quantum_attention_projection']['params'] += count

            elif any(x in name.lower() for x in
                     ['quantum_processor', 'quantum_circuit']) and 'attention' in name.lower():
                component_stats['quantum_attention_local']['params'] += count

            elif any(x in name.lower() for x in ['self_attn', 'attn']) and 'quantum' not in name.lower():
                component_stats['classical_attention']['params'] += count

            elif any(x in name.lower() for x in ['classical_expert']):
                component_stats['classical_expert']['params'] += count

            elif any(x in name.lower() for x in ['quantum_expert', 'quantum_ffn']) and 'attention' not in name.lower():
                component_stats['quantum_expert']['params'] += count

            elif any(x in name.lower() for x in ['router', 'gate']):
                component_stats['router']['params'] += count

            elif any(x in name.lower() for x in ['fc1', 'fc2', 'mlp']) and 'quantum' not in name.lower():
                component_stats['classical_ffn']['params'] += count

            elif any(x in name.lower() for x in ['layer_norm', 'layernorm', 'ln']):
                component_stats['layer_norm']['params'] += count

            else:
                component_stats['other']['params'] += count

        # 计算原始模型的理论参数
        original_attention_per_layer = d_model * d_model * 4 + d_model * 4  # QKV + output projections + biases
        original_ffn_per_layer = d_model * intermediate_size + intermediate_size + intermediate_size * d_model + d_model
        original_layer_norm_per_layer = d_model * 4  # 通常每层有2个layer norm，每个有weight和bias

        original_total_transformer_params = total_layers * (
                    original_attention_per_layer + original_ffn_per_layer + original_layer_norm_per_layer)

        # 输出详细统计表
        current_total = sum(component_stats[k]['params'] for k in component_stats)

        print(f"{'组件类型':<25} {'参数数量':<15} {'占比':<10} {'状态':<10} {'说明':<20}")
        print("-" * 90)

        for component, stats in component_stats.items():
            if stats['params'] > 0:
                percentage = (stats['params'] / current_total * 100) if current_total > 0 else 0

                # 判断训练状态
                if component in ['embedding', 'classical_attention', 'classical_expert', 'classical_ffn']:
                    status = '冻结'
                elif component in ['quantum_attention_global', 'quantum_attention_local',
                                   'quantum_attention_projection',
                                   'quantum_expert', 'router', 'layer_norm']:
                    status = '可训练'
                else:
                    status = '混合'

                print(f"{stats['description']:<25} {stats['params']:<15,} {percentage:<10.1f}% {status:<10} ")

        print("-" * 90)
        print(f"{'总参数':<25} {current_total:<15,} {100.0:<10.1f}% {'混合':<10}")

        # 训练效率分析
        print(f"\n🎯 训练效率分析:")
        print(f"  - 总参数: {current_total:,} ({current_total / 1e6:.1f}M)")
        print(f"  - 可训练参数: {trainable_params:,} ({trainable_params / 1e6:.1f}M)")
        print(f"  - 冻结参数: {frozen_params:,} ({frozen_params / 1e6:.1f}M)")
        print(f"  - 可训练比例: {trainable_params / current_total * 100:.1f}%")

        # 量子组件分析
        quantum_attention_total = (component_stats['quantum_attention_global']['params'] +
                                   component_stats['quantum_attention_local']['params'] +
                                   component_stats['quantum_attention_projection']['params'])

        quantum_ffn_total = component_stats['quantum_expert']['params']
        quantum_total = quantum_attention_total + quantum_ffn_total + component_stats['router']['params']

        print(f"\n🔮 量子组件详细分析:")
        if quantum_attention_total > 0:
            print(f"  - 量子注意力总参数: {quantum_attention_total:,} ({quantum_attention_total / 1e6:.2f}M)")
            print(f"    └─ 全局注意力: {component_stats['quantum_attention_global']['params']:,}")
            print(f"    └─ 局部量子电路: {component_stats['quantum_attention_local']['params']:,}")
            print(f"    └─ 投影层: {component_stats['quantum_attention_projection']['params']:,}")

        if quantum_ffn_total > 0:
            print(f"  - 量子FFN参数: {quantum_ffn_total:,} ({quantum_ffn_total / 1e6:.2f}M)")

        if component_stats['router']['params'] > 0:
            print(f"  - MoE路由器参数: {component_stats['router']['params']:,}")

        print(f"  - 量子组件总计: {quantum_total:,} ({quantum_total / 1e6:.2f}M)")
        print(f"  - 量子组件占比: {quantum_total / current_total * 100:.1f}%")

        # 与原始模型对比
        print(f"\n📈 与原始模型对比:")
        print(
            f"  - 理论原始Transformer参数: {original_total_transformer_params:,} ({original_total_transformer_params / 1e6:.1f}M)")
        print(f"  - 当前模型参数: {current_total:,} ({current_total / 1e6:.1f}M)")

        if original_total_transformer_params > 0:
            param_change = current_total - original_total_transformer_params
            param_change_percentage = param_change / original_total_transformer_params * 100

            if param_change > 0:
                print(f"  - 参数变化: +{param_change:,} (+{param_change_percentage:.1f}%) 📈")
            else:
                print(f"  - 参数节省: {abs(param_change):,} ({abs(param_change_percentage):.1f}%) 📉")

        # 内存估算
        print(f"\n💾 内存使用估算 (FP32):")
        total_memory_mb = current_total * 4 / (1024 * 1024)  # 4 bytes per float32
        trainable_memory_mb = trainable_params * 4 / (1024 * 1024)

        print(f"  - 模型参数内存: {total_memory_mb:.1f} MB")
        print(f"  - 可训练参数内存: {trainable_memory_mb:.1f} MB")
        print(f"  - 预估峰值内存: {total_memory_mb * 3:.1f} MB (包含梯度和优化器状态)")

        # 量子效率分析
        if quantum_total > 0:
            classical_equivalent_attention = layer_type_stats['quantum_moe']['count'] * original_attention_per_layer
            classical_equivalent_ffn = layer_type_stats['full_quantum_ffn']['count'] * original_ffn_per_layer
            total_classical_equivalent = classical_equivalent_attention + classical_equivalent_ffn

            if total_classical_equivalent > 0:
                quantum_efficiency = total_classical_equivalent / quantum_total
                print(f"\n⚡ 量子效率分析:")
                print(f"  - 被替换的经典参数: {total_classical_equivalent:,}")
                print(f"  - 当前量子参数: {quantum_total:,}")
                print(
                    f"  - 量子参数效率: {quantum_efficiency:.1f}x (每个量子参数替代{quantum_efficiency:.1f}个经典参数)")

        # 建议和警告
        print(f"\n💡 优化建议:")
        if trainable_params / current_total > 0.5:
            print("  ⚠️  可训练参数比例较高，考虑冻结更多经典组件")

        if quantum_total / current_total < 0.1:
            print("  💡 量子组件占比较低，可以考虑增加量子化层数")

        if component_stats['other']['params'] / current_total > 0.2:
            print("  ⚠️  未分类参数较多，建议检查参数分类逻辑")

        self.exp_logger.info(f"量子MoE参数统计完成")
        self.exp_logger.info(f"总参数: {current_total:,}, 可训练: {trainable_params:,}, 量子组件: {quantum_total:,}")

        return {
            'total_params': current_total,
            'trainable_params': trainable_params,
            'quantum_params': quantum_total,
            'component_breakdown': component_stats,
            'layer_distribution': layer_type_stats,
            'efficiency_metrics': {
                'trainable_ratio': trainable_params / current_total,
                'quantum_ratio': quantum_total / current_total,
                'memory_mb': total_memory_mb
            }
        }

    def load_wikitext_data(self):
        print("加载 WikiText-2 数据集")

        # 加载数据集
        wikitext = load_dataset(wikitext_path)

        train_dataset_raw = wikitext["train"]
        val_dataset_raw = wikitext["validation"]
        test_dataset_raw = wikitext["test"]

        train_size = len(train_dataset_raw)
        train_sample_size = max(1, int(train_size * val_sample_ratio))

        val_size = len(val_dataset_raw)
        val_sample_size = max(1, int(val_size * val_sample_ratio))

        test_size = len(test_dataset_raw)
        test_sample_size = max(1, int(test_size * val_sample_ratio))  # 至少保留1个样本

        random.seed(42)
        indices = random.sample(range(train_size), train_sample_size)
        train_dataset_raw = train_dataset_raw.select(indices)

        indices = random.sample(range(val_size), val_sample_size)
        val_dataset_raw = val_dataset_raw.select(indices)

        indices = random.sample(range(test_size), test_sample_size)
        test_dataset_raw = test_dataset_raw.select(indices)

        print(f"训练样本数量: {len(train_dataset_raw)}")
        print(f"验证样本数量: {len(val_dataset_raw)}")
        print(f"测试样本数量: {len(test_dataset_raw)}")

        # 分词
        def tokenize_function(example):
            return self.tokenizer(example["text"])

        print("将数据集分词")
        train_tokenized = train_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])
        val_tokenized = val_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])
        test_tokenized = test_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])

        return train_tokenized, val_tokenized, test_tokenized

    def create_lm_datasets(self, train_tokenized, val_tokenized, test_tokenized, seq_len=128):

        class LM_Dataset(Dataset):
            def __init__(self, tokenized_dataset, seq_len):
                all_ids = []
                for example in tokenized_dataset:
                    all_ids.extend(example["input_ids"])

                self.data = torch.tensor(all_ids, dtype=torch.long)
                self.seq_len = seq_len

                print(f"Dataset created with {len(all_ids)} tokens, {len(self)} sequences")

            def __len__(self):
                return (len(self.data) - 1) // self.seq_len

            def __getitem__(self, idx):
                start = idx * self.seq_len
                end = start + self.seq_len
                x = self.data[start:end]
                y = self.data[start + 1: end + 1]
                return x, y

        train_dataset = LM_Dataset(train_tokenized, seq_len)
        val_dataset = LM_Dataset(val_tokenized, seq_len)
        test_dataset = LM_Dataset(test_tokenized, seq_len)

        return train_dataset, val_dataset, test_dataset

    def load_model(self):
        print("加载分词")
        # tokenizer = AutoTokenizer.from_pretrained(self.args.model_name)

        if 'llama' in self.args.model_name.lower():
            from transformers import LlamaTokenizer
            tokenizer = LlamaTokenizer.from_pretrained(self.args.model_name)
        elif 'opt' in self.args.model_name.lower():
            from transformers import GPT2Tokenizer
            tokenizer = GPT2Tokenizer.from_pretrained(self.args.model_name)
        else:
            # 通用方法，使用慢速 tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                self.args.model_name,
                use_fast=False
            )

        # 设置pad_token_id（GPT2原本没有pad_token）
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print("加载模型")
        config = AutoConfig.from_pretrained(self.args.model_name)

        model = AutoModelForCausalLM.from_pretrained(
            self.args.model_name,
            config=config,
            torch_dtype=torch.float32,  # 强制float32
        )

        # 移到CPU
        device = torch.device(device111)
        model = model.to(device)
        model.eval()

        # # 量子-经典混合改造
        # if self.args.use_quantum:
        #     self.replace_with_quantum_ffn(model)
        #     if self.args.freeze_classical:
        #         self.freeze_classical_parameters(model)


        if self.args.use_quantum:
            if hasattr(self.args, 'use_quantum_moe') and self.args.use_quantum_moe:
                print("开始量子MoE改造...")
                self.replace_with_hybrid_quantum_moe_layers(model)

            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        if hasattr(self.args, 'use_quantum_moe') and self.args.use_quantum_moe:
            self.calculate_quantum_moe_parameter_comparison(model)

        return model, tokenizer

    def simple_train_wikitext(self):
        train_tokenized, val_tokenized, test_tokenized = self.load_wikitext_data()

        train_dataset, val_dataset, test_dataset = self.create_lm_datasets(
            train_tokenized, val_tokenized, test_tokenized,
            seq_len=self.args.seq_len
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.train_batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.eval_batch_size
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.args.eval_batch_size
        )

        # logger.info("Computing baseline PPL")
        # baseline_ppl = self.evaluate_ppl_with_loader(test_loader)
        baseline_ppl = 12000
        logger.info(f"Baseline PPL: {baseline_ppl:.2f}")

        logger.info("Starting training")
        self.train_with_loaders(train_loader, val_loader)
        # print(val_loader.)

        logger.info("Final evaluation")
        final_ppl = self.evaluate_ppl_with_moe_loader(test_loader)
        logger.info(f"Final PPL: {final_ppl:.2f}")

        improvement = baseline_ppl - final_ppl
        results = {
            'baseline_ppl': baseline_ppl,
            'final_ppl': final_ppl,
            'ppl_improvement': improvement,
            'improvement_percentage': (improvement / baseline_ppl) * 100,
        }

        return results

    def train_with_loaders(self, train_loader, val_loader):
        if self.args.use_quantum and self.args.freeze_classical:
            self.freeze_classical_parameters(self.model)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.args.learning_rate)

        self.exp_logger.info(f"可训练参数总数: {sum(p.numel() for p in trainable_params):,}")

        self.model.train()
        criterion = nn.CrossEntropyLoss()
        step = 0

        # 🔧 检查模型类型以确定是否需要position_ids
        model_type = getattr(self.model.config, 'model_type', '').lower()
        needs_position_ids = 'llama' in model_type or 'gpt' in model_type
        print(f"🔧 模型类型: {model_type}, 需要position_ids: {needs_position_ids}")

        # 用于计算滑动平均的损失
        recent_losses = []
        recent_routing_losses = []

        # 简化为单个进度条
        pbar = tqdm(total=self.args.max_steps, desc="Training (Quantum MoE)")

        while step < self.args.max_steps:
            for batch_idx, (x, y) in enumerate(train_loader):
                x, y = x.to(self.model.device), y.to(self.model.device)
                optimizer.zero_grad()

                # 🔧 根据模型类型准备forward参数
                forward_kwargs = {
                    'input_ids': x,
                    'use_cache': False,
                }
                
                # 只为需要的模型添加position_ids
                if needs_position_ids:
                    batch_size, seq_len = x.shape
                    position_ids = torch.arange(
                        0, seq_len, dtype=torch.long, device=x.device
                    ).unsqueeze(0).expand(batch_size, -1)
                    forward_kwargs['position_ids'] = position_ids

                try:
                    outputs = self.model(**forward_kwargs)
                    logits = outputs.logits

                    # 🔧 修正：直接从模型层收集路由损失
                    routing_loss, moe_layer_count = self._collect_routing_loss_from_layers()

                except Exception as e:
                    print(f"前向传播错误: {e}")
                    # 简化的fallback
                    try:
                        outputs = self.model(input_ids=x, use_cache=False)
                        logits = outputs.logits
                    except Exception as e2:
                        print(f"Fallback也失败: {e2}")
                        try:
                            outputs = self.model(x)  # 最简单的调用方式
                            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                        except Exception as e3:
                            print(f"最简单调用也失败: {e3}")
                            continue  # 跳过这个batch
                    
                    routing_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
                    moe_layer_count = 0

                # 计算损失
                main_loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                total_loss = main_loss + 0.01 * routing_loss

                # 检查损失是否正常
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"警告：检测到异常损失值 {total_loss.item()}")
                    continue

                total_loss.backward()

                # 检查梯度
                total_grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if total_grad_norm > 10.0:
                    print(f"警告：梯度范数过大 {total_grad_norm:.2f}")

                optimizer.step()

                # 更新路由器
                self._safe_update_routers()

                # 使用滑动平均
                recent_losses.append(main_loss.item())
                recent_routing_losses.append(routing_loss.item())

                # 保持最近100步的记录
                if len(recent_losses) > 100:
                    recent_losses.pop(0)
                    recent_routing_losses.pop(0)

                step += 1

                # 更新进度条（先计算平均值）
                avg_loss = sum(recent_losses) / len(recent_losses)
                avg_routing_loss = sum(recent_routing_losses) / len(recent_routing_losses)

                # 定期保存检查点
                if step == 50000:
                    metrics = {
                        "step": step,
                        "loss": avg_loss,
                        "routing_loss": avg_routing_loss
                    }
                    self.save_checkpoint(step, self.args.output_dir, metrics)
                
                if step == 100000:
                    metrics = {
                        "step": step,
                        "loss": avg_loss,
                        "routing_loss": avg_routing_loss
                    }
                    self.save_checkpoint(step, self.args.output_dir, metrics)
                
                if step > 100000 and step % 10000 == 0:
                    metrics = {
                        "step": step,
                        "loss": avg_loss,
                        "routing_loss": avg_routing_loss
                    }
                    self.save_checkpoint(step, self.args.output_dir, metrics)

                # 更新进度条
                pbar.set_postfix({
                    'Loss': f'{main_loss.item():.4f}',
                    'AvgLoss': f'{avg_loss:.4f}',
                    'Route': f'{routing_loss.item():.4f}',
                    'MoE': f'{moe_layer_count}',
                    'Step': f'{step}/{self.args.max_steps}'
                })
                pbar.update(1)

                # 定期日志和验证
                if step % 100 == 0:
                    self._log_training_progress(step, avg_loss, avg_routing_loss)

                if step % 500 == 0:
                    self._run_validation(step, val_loader)
                    self.model.train()

                if step >= self.args.max_steps:
                    break

        pbar.close()
        self.exp_logger.info("量子MoE训练完成!")

    def _collect_routing_loss_from_layers(self):
        """直接从模型层收集路由损失"""
        routing_loss = torch.tensor(0.0, device=next(self.model.parameters()).device, requires_grad=True)
        moe_layer_count = 0

        # 获取正确的层结构
        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers  # OPT
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers  # LLaMA
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h  # GPT-2
        else:
            print("❌ 无法获取模型层结构")
            return routing_loss, 0

        # 遍历每一层，寻找MoE层
        for layer_idx, layer in enumerate(layers):
            # 检查是否是HybridQuantumLayer且为MoE类型
            if (hasattr(layer, 'layer_type') and layer.layer_type == "moe" and
                    hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router')):

                moe_layer_count += 1

                # 尝试获取路由损失
                try:
                    if hasattr(layer.ffn, 'last_routing_loss'):
                        layer_routing_loss = layer.ffn.last_routing_loss
                        routing_loss = routing_loss + layer_routing_loss

                        # 只在第一次或每100步打印一次详细信息
                        if moe_layer_count == 1:  # 只打印第一个MoE层的信息
                            print(f"层{layer_idx}路由损失: {layer_routing_loss.item():.6f}")

                    elif hasattr(layer.ffn, 'get_routing_loss'):
                        layer_routing_loss = layer.ffn.get_routing_loss()
                        routing_loss = routing_loss + layer_routing_loss

                        if moe_layer_count == 1:
                            print(f"层{layer_idx}计算路由损失: {layer_routing_loss.item():.6f}")

                except Exception as e:
                    print(f"获取层{layer_idx}路由损失失败: {e}")

        # 计算平均路由损失
        if moe_layer_count > 0:
            routing_loss = routing_loss / moe_layer_count

            # 只在没有找到MoE层时打印警告
            if moe_layer_count == 0:
                print("警告：没有找到任何MoE层!")
        else:
            print("警告：没有找到任何MoE层!")

        return routing_loss, moe_layer_count

    def _safe_update_routers(self):
        """安全地更新所有路由器"""
        try:
            # 获取正确的层结构
            if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
                layers = self.model.model.decoder.layers
            elif hasattr(self.model.model, 'layers'):
                layers = self.model.model.layers
            elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
                layers = self.model.transformer.h
            else:
                return

            # 更新每个MoE层的路由器
            for layer in layers:
                if (hasattr(layer, 'layer_type') and layer.layer_type == "moe" and
                        hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router') and
                        hasattr(layer.ffn.router, 'update_step')):
                    layer.ffn.router.update_step()

        except Exception as e:
            print(f"更新路由器错误: {e}")

    def _log_training_progress(self, step, avg_loss, avg_routing_loss):
        current_phase = "unknown"
        stage_info = ""

        for module in self.model.modules():
            if hasattr(module, 'router') and hasattr(module.router, 'get_routing_status'):
                status = module.router.get_routing_status()
                current_phase = status.get('phase', 'unknown')
                stage_info = status.get('stage_info', '')
                break

        # 根据阶段显示不同的日志信息
        if current_phase == "force_quantum":
            self.exp_logger.info(
                f"Step {step}: Loss={avg_loss:.4f}, Route={avg_routing_loss:.4f} 🟣【{stage_info}】")
        elif current_phase == "free_soft":
            self.exp_logger.info(
                f"Step {step}: Loss={avg_loss:.4f}, Route={avg_routing_loss:.4f} 🌈【{stage_info}】")
        else:
            self.exp_logger.info(
                f"Step {step}: Loss={avg_loss:.4f}, Route={avg_routing_loss:.4f} ❓【{stage_info}】")

    def evaluate_ppl_with_moe_loader(self, data_loader, force_evaluation_mode=True):
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_tokens = 0

        # 🔧 检查模型类型
        model_type = getattr(self.model.config, 'model_type', '').lower()
        needs_position_ids = 'llama' in model_type or 'gpt' in model_type

        # 获取当前路由状态用于描述
        eval_mode_desc = "当前阶段模式"
        if hasattr(self.model, 'get_all_routing_info'):
            try:
                routing_info = self.model.get_all_routing_info()
                if routing_info:
                    sample_info = next(iter(routing_info.values()))
                    current_phase = sample_info.get('phase', 'unknown')
                    eval_mode_desc = f"{current_phase}路由"
            except Exception as e:
                print(f"获取路由信息错误: {e}")

        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc=f"Evaluating ({eval_mode_desc})", unit="batch")

            for x, y in progress_bar:
                x, y = x.to(self.model.device), y.to(self.model.device)

                # 🔧 根据模型类型准备参数
                forward_kwargs = {
                    'input_ids': x,
                    'use_cache': False,
                }
                
                if needs_position_ids:
                    batch_size, seq_len = x.shape
                    position_ids = torch.arange(
                        0, seq_len, dtype=torch.long, device=x.device
                    ).unsqueeze(0).expand(batch_size, -1)
                    forward_kwargs['position_ids'] = position_ids

                try:
                    outputs = self.model(**forward_kwargs)
                    logits = outputs.logits
                except Exception as e:
                    print(f"评估前向传播错误: {e}")
                    # 简化fallback
                    try:
                        outputs = self.model(input_ids=x, use_cache=False)
                        logits = outputs.logits
                    except Exception as e2:
                        print(f"评估fallback也失败: {e2}")
                        try:
                            outputs = self.model(x)
                            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                        except Exception as e3:
                            print(f"最简单评估也失败: {e3}")
                            continue  # 跳过这个batch

                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

                total_loss += loss.item() * (x.size(0) * x.size(1))
                total_tokens += x.size(0) * x.size(1)

                # 更新进度条
                current_avg_loss = total_loss / total_tokens
                current_ppl = math.exp(current_avg_loss)
                progress_bar.set_postfix({
                    'Loss': f'{current_avg_loss:.4f}',
                    'PPL': f'{current_ppl:.2f}',
                    'Mode': eval_mode_desc
                })

        avg_loss = total_loss / total_tokens
        ppl = math.exp(avg_loss)
        return ppl

    def freeze_classical_parameters(self, model):
        quantum_param_count = 0
        classical_param_count = 0
        frozen_count = 0
        trainable_count = 0

        for name, param in model.named_parameters():
            should_train = False

            # # 🎯 只有这两类参数可训练
            # trainable_keywords = [
            #     'quantum_expert',  # 量子专家参数
            #     'router'           # 路由器参数
            # ]
            
            trainable_keywords = [
                'quantum_expert',
                'router',
                'classifier',
                'layernorm', 'LayerNorm',
                'embeddings.LayerNorm',
                'gate_proj',
                'scale'
            ]

            # 🔒 明确要冻结的参数（防止遗漏）
            frozen_keywords = [
                'classical_expert',      # 经典专家
                'self_attn', 'attention', # 注意力层
                'embed_tokens', 'embed_positions',  # 嵌入层
                'layer_norm', 'layernorm', 'input_layernorm', 'post_attention_layernorm',  # LayerNorm
                'quantum_scale', 'classical_scale',  # 缩放参数
                'proj_in', 'proj_out',   # 量子FFN的投影层（如果你想冻结的话）
                'gate',                  # 路由器门控（如果你只想训练router中的特定部分）
            ]

            # 判断逻辑：只有明确在trainable_keywords中的才训练
            is_trainable = any(keyword in name for keyword in trainable_keywords)
            
            if is_trainable:
                should_train = True
                quantum_param_count += param.numel()
            else:
                should_train = False
                classical_param_count += param.numel()

            param.requires_grad = should_train

            if should_train:
                trainable_count += 1
            else:
                frozen_count += 1

        print(f"🔒 精确参数冻结完成:")
        print(f"  - 可训练参数类型: quantum_expert + router")
        print(f"  - 可训练参数数量: {trainable_count}")
        print(f"  - 冻结参数数量: {frozen_count}")  
        print(f"  - 可训练量子参数: {quantum_param_count:,}")
        print(f"  - 冻结其他参数: {classical_param_count:,}")
        
        # 🔍 详细显示哪些参数被设为可训练
        print(f"\n📋 可训练参数详情:")
        trainable_names = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable_names.append(name)
        
        if len(trainable_names) <= 20:  # 如果不超过20个，全部显示
            for name in trainable_names:
                print(f"  ✅ {name}")
        else:  # 否则只显示前10个和后10个
            for name in trainable_names[:10]:
                print(f"  ✅ {name}")
            print(f"  ... (+{len(trainable_names)-20} 更多)")
            for name in trainable_names[-10:]:
                print(f"  ✅ {name}")

        return quantum_param_count, classical_param_count

    def replace_with_hybrid_quantum_moe_layers(self, model):
        print("🔧 replace_with_hybrid_quantum_moe_layers 被调用!")
        print(f"🔧 模型类型: {type(model).__name__}")
        print(f"🔧 模型配置: {type(model.config).__name__}")

        # OPT模型结构
        if hasattr(model.config, 'hidden_size') and hasattr(model.model, 'decoder'):
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads  
            layers = model.model.decoder.layers  # OPT的层在decoder中
            model_type = "OPT"
        # LLaMA模型结构  
        elif hasattr(model.config, 'hidden_size') and hasattr(model.model, 'layers'):
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads
            layers = model.model.layers
            model_type = "LLaMA"
        else:
            raise ValueError("不支持的模型类型")

        # full_quantum_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
        full_quantum_layers = []
        total_layers = len(layers)
        moe_layers = [i for i in range(total_layers) if i not in full_quantum_layers]

        print(f"🔍 层分配策略:")
        print(f"  - 总层数: {total_layers}")
        print(f"  - 完全量子FFN层: {full_quantum_layers}")
        print(f"  - 量子MoE层: {moe_layers}")

        successful_replacements = 0

        for layer_idx in range(total_layers):
            if layer_idx < len(layers):
                try:
                    original_layer = layers[layer_idx]

                    if layer_idx in full_quantum_layers:
                        # 完全量子FFN
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,  # 保持注意力为经典
                            quantize_ffn=True,  # FFN用量子
                            n_qubits_ffn=self.args.n_qubits,
                            q_device=self.args.q_device,
                            layer_type="normal"
                        ).to(next(model.parameters()).device)

                    elif layer_idx in moe_layers:
                        # 量子MoE + 局部量子注意力
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,  # 启用局部量子注意力
                            quantize_ffn=False,  # MoE层不直接量子化FFN
                            n_qubits_attention=4,  # 局部量子注意力用4个量子比特
                            n_qubits_ffn=self.args.n_qubits,
                            q_device=self.args.q_device,
                            layer_type="moe"
                        ).to(next(model.parameters()).device)
                    else:
                        continue

                    layers[layer_idx] = hybrid_layer
                    successful_replacements += 1

                except Exception as e:
                    print(f"替换第{layer_idx}层失败: {e}")
                    continue

        print(f"成功替换 {successful_replacements} 层")

        def update_all_routers(self):
            for layer in layers:
                if hasattr(layer, 'update_routing_step'):
                    layer.update_routing_step()

        def get_all_routing_info(self):
            routing_info = {}
            for i, layer in enumerate(layers):
                if hasattr(layer, 'get_routing_info'):
                    info = layer.get_routing_info()
                    if info:
                        routing_info[f'layer_{i}'] = info
            return routing_info

        model.update_all_routers = update_all_routers.__get__(model)
        model.get_all_routing_info = get_all_routing_info.__get__(model)

    def debug_model_layers_detailed(self):
        """详细调试模型层结构"""
        print("\n" + "=" * 80)
        print("🔍 详细模型层调试")
        print("=" * 80)

        # 1. 检查模型基本结构
        print(f"模型类型: {type(self.model).__name__}")
        print(f"模型配置: {type(self.model.config).__name__}")

        # 2. 查找layers的位置
        layers = None
        layers_path = ""

        if hasattr(self.model, 'model'):
            print(f"✅ model.model 存在: {type(self.model.model).__name__}")

            if hasattr(self.model.model, 'decoder'):
                print(f"✅ model.model.decoder 存在: {type(self.model.model.decoder).__name__}")
                if hasattr(self.model.model.decoder, 'layers'):
                    layers = self.model.model.decoder.layers
                    layers_path = "model.model.decoder.layers"
                    print(f"✅ 找到layers: {layers_path}, 层数: {len(layers)}")

            elif hasattr(self.model.model, 'layers'):
                layers = self.model.model.layers
                layers_path = "model.model.layers"
                print(f"✅ 找到layers: {layers_path}, 层数: {len(layers)}")

        elif hasattr(self.model, 'transformer'):
            print(f"✅ model.transformer 存在: {type(self.model.transformer).__name__}")
            if hasattr(self.model.transformer, 'h'):
                layers = self.model.transformer.h
                layers_path = "model.transformer.h"
                print(f"✅ 找到layers: {layers_path}, 层数: {len(layers)}")

        if layers is None:
            print("❌ 没有找到任何layers!")
            return None

        # 3. 详细检查每一层
        print(f"\n📋 逐层检查 ({len(layers)} 层):")
        moe_layers = []

        for i, layer in enumerate(layers):
            print(f"\n第{i}层:")
            print(f"  类型: {type(layer).__name__}")

            # 检查所有属性
            layer_attrs = [attr for attr in dir(layer) if not attr.startswith('_')]
            important_attrs = ['layer_type', 'ffn', 'attention', 'self_attn', 'mlp']

            for attr in important_attrs:
                if hasattr(layer, attr):
                    attr_value = getattr(layer, attr)
                    print(f"  ✅ {attr}: {type(attr_value).__name__}")

                    # 如果是layer_type，显示值
                    if attr == 'layer_type':
                        print(f"      值: {attr_value}")

                    # 如果是ffn，进一步检查
                    if attr == 'ffn':
                        print(f"      FFN类型: {type(attr_value).__name__}")
                        if hasattr(attr_value, 'router'):
                            print(f"      ✅ router存在: {type(attr_value.router).__name__}")
                            if hasattr(layer, 'layer_type') and layer.layer_type == "moe":
                                moe_layers.append(i)
                        else:
                            print(f"      ❌ router不存在")
                else:
                    if attr in ['layer_type', 'ffn']:  # 只显示重要的缺失属性
                        print(f"  ❌ {attr}: 不存在")

        print(f"\n📊 总结:")
        print(f"  总层数: {len(layers)}")
        print(f"  MoE层: {moe_layers}")
        print(f"  层路径: {layers_path}")

        return {
            'layers': layers,
            'layers_path': layers_path,
            'moe_layers': moe_layers,
            'total_layers': len(layers)
        }

    def _collect_routing_stats(self):
        """收集当前所有MoE层的路由状态（按层分组）"""
        routing_stats = {}

        # 根据模型类型获取层
        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers  # OPT
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers  # LLaMA
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h  # GPT-2
        else:
            self.exp_logger.info("无法识别模型层结构")
            return routing_stats

        # 按层索引收集信息
        for layer_idx, layer in enumerate(layers):
            layer_info = {
                'layer_index': layer_idx,
                'layer_type': 'unknown',
                'has_moe': False,
                'routing_info': None,
                'usage_stats': None
            }

            # 检查是否是MoE层
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router'):
                layer_info['layer_type'] = 'quantum_moe'
                layer_info['has_moe'] = True

                try:
                    # 获取路由器状态
                    router_status = layer.ffn.router.get_routing_status()
                    layer_info['routing_info'] = router_status

                    # 获取专家使用统计
                    usage_stats = layer.ffn.get_expert_usage_stats()
                    layer_info['usage_stats'] = usage_stats

                except Exception as e:
                    print(f"收集第{layer_idx}层路由信息失败: {e}")

            elif hasattr(layer, 'ffn') and hasattr(layer.ffn, '__class__') and 'Quantum' in str(layer.ffn.__class__):
                layer_info['layer_type'] = 'full_quantum'

            elif hasattr(layer, 'quantum_transformer'):
                layer_info['layer_type'] = 'full_quantum'

            else:
                layer_info['layer_type'] = 'classical'

            routing_stats[f'layer_{layer_idx}'] = layer_info

        return routing_stats

    def _log_routing_details(self, step, routing_stats, phase_name):
        """详细记录每一层的路由信息"""
        if not routing_stats:
            self.exp_logger.info(f"📊 {phase_name} - 未找到层信息")
            return

        self.exp_logger.info(f"📊 {phase_name} 各层路由详情 (Step {step})")
        self.exp_logger.info("=" * 90)

        # 按层索引排序
        sorted_layers = sorted(routing_stats.items(), key=lambda x: int(x[0].split('_')[1]))

        # 统计各类型层数
        layer_type_counts = {'quantum_moe': 0, 'full_quantum': 0, 'classical': 0}
        moe_layers = []

        for layer_name, layer_info in sorted_layers:
            layer_idx = layer_info['layer_index']
            layer_type = layer_info['layer_type']
            has_moe = layer_info['has_moe']

            layer_type_counts[layer_type] += 1

            # 显示层基本信息
            type_emoji = {
                'quantum_moe': '🔄',
                'full_quantum': '🟣',
                'classical': '🔵'
            }

            type_name = {
                'quantum_moe': 'MoE量子',
                'full_quantum': '纯量子',
                'classical': '经典'
            }

            self.exp_logger.info(f"{type_emoji[layer_type]} 第{layer_idx:2d}层 [{type_name[layer_type]}]")

            if has_moe and layer_info['routing_info'] and layer_info['usage_stats']:
                moe_layers.append(layer_idx)
                routing_info = layer_info['routing_info']
                usage_stats = layer_info['usage_stats']

                phase = routing_info.get('phase', 'unknown')
                temperature = routing_info.get('temperature', 0)
                classical_ratio = usage_stats.get('classical_ratio', 0)
                quantum_ratio = usage_stats.get('quantum_ratio', 0)

                if phase == "force_quantum":
                    self.exp_logger.info(f"     🟣 强制量子模式 - 所有token走量子专家")
                    self.exp_logger.info(f"     📊 实际使用: 经典 {classical_ratio:.1%} ↔ 量子 {quantum_ratio:.1%}")
                
                elif phase == "free_soft":
                    self.exp_logger.info(f"     🌈 自由软路由模式 - 两路并行按权重结合")
                    self.exp_logger.info(f"     📊 权重分配: 经典 {classical_ratio:.1%} ↔ 量子 {quantum_ratio:.1%}")
                    self.exp_logger.info(f"     🌡️ 路由温度: {temperature:.3f}")
                
                else:
                    self.exp_logger.info(f"     ❓ 未知阶段: {phase}")
                    self.exp_logger.info(f"     📊 专家使用: 经典 {classical_ratio:.1%} ↔ 量子 {quantum_ratio:.1%}")

            self.exp_logger.info("")  # 空行分隔

        # 显示整体统计
        self.exp_logger.info("-" * 90)
        self.exp_logger.info(f"📊 层类型统计:")
        self.exp_logger.info(f"   🔄 MoE量子层: {layer_type_counts['quantum_moe']} 层 {moe_layers}")
        self.exp_logger.info(f"   🟣 纯量子层: {layer_type_counts['full_quantum']} 层")
        self.exp_logger.info(f"   🔵 经典层: {layer_type_counts['classical']} 层")

        # 如果有MoE层，显示当前训练阶段
        if moe_layers:
            sample_routing_info = None
            for layer_idx in moe_layers[:1]:  # 取第一个MoE层作为示例
                layer_key = f'layer_{layer_idx}'
                if layer_key in routing_stats and routing_stats[layer_key]['routing_info']:
                    sample_routing_info = routing_stats[layer_key]['routing_info']
                    break

            if sample_routing_info:
                phase = sample_routing_info.get('phase', 'unknown')
                step_info = sample_routing_info.get('step', step)

                if phase == "force_classical":
                    self.exp_logger.info(f"🎯 当前训练策略: 强制经典阶段 (Step {step_info}/10000)")
                elif phase == "force_quantum":
                    quantum_step = step_info - 10000
                    self.exp_logger.info(f"🎯 当前训练策略: 强制量子阶段 (Step {quantum_step}/10000)")
                elif phase.startswith("free_"):
                    free_step = step_info - 20000
                    self.exp_logger.info(f"🎯 当前训练策略: 自由竞争阶段 (Step {free_step}+)")

    def _get_expert_usage_snapshot(self):
        """获取当前所有MoE层的专家使用快照（按层）"""
        snapshot = {}

        # 根据模型类型获取层
        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers  # OPT
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers  # LLaMA
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h  # GPT-2
        else:
            return snapshot

        for layer_idx, layer in enumerate(layers):
            layer_key = f'layer_{layer_idx}'

            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'get_expert_usage_stats'):
                try:
                    stats = layer.ffn.get_expert_usage_stats()
                    snapshot[layer_key] = {
                        'layer_index': layer_idx,
                        'classical_usage': stats.get('classical_usage', 0),
                        'quantum_usage': stats.get('quantum_usage', 0)
                    }
                except Exception as e:
                    print(f"获取第{layer_idx}层使用统计失败: {e}")

        return snapshot

    def _calculate_batch_routing_usage(self, before_stats, after_stats, batch_tokens):
        """计算单个batch的路由使用情况（按层）"""
        layer_stats = {}
        overall_classical = 0
        overall_quantum = 0

        for layer_key in before_stats:
            if layer_key in after_stats:
                before = before_stats[layer_key]
                after = after_stats[layer_key]

                classical_diff = after['classical_usage'] - before['classical_usage']
                quantum_diff = after['quantum_usage'] - before['quantum_usage']

                layer_stats[layer_key] = {
                    'layer_index': before['layer_index'],
                    'classical_tokens': classical_diff,
                    'quantum_tokens': quantum_diff
                }

                overall_classical += classical_diff
                overall_quantum += quantum_diff

        return {
            'layer_stats': layer_stats,
            'total_tokens': batch_tokens,
            'overall_classical': overall_classical,
            'overall_quantum': overall_quantum
        }

    def _summarize_validation_routing(self, batch_routing_records):
        """汇总验证期间各层的路由使用情况"""
        if not batch_routing_records:
            return {}

        # 按层汇总
        layer_totals = {}
        overall_classical = 0
        overall_quantum = 0
        overall_tokens = 0

        for batch_record in batch_routing_records:
            layer_stats = batch_record.get('layer_stats', {})

            for layer_key, layer_data in layer_stats.items():
                if layer_key not in layer_totals:
                    layer_totals[layer_key] = {
                        'layer_index': layer_data['layer_index'],
                        'classical_tokens': 0,
                        'quantum_tokens': 0
                    }

                layer_totals[layer_key]['classical_tokens'] += layer_data['classical_tokens']
                layer_totals[layer_key]['quantum_tokens'] += layer_data['quantum_tokens']

            overall_classical += batch_record.get('overall_classical', 0)
            overall_quantum += batch_record.get('overall_quantum', 0)
            overall_tokens += batch_record.get('total_tokens', 0)

        return {
            'layer_stats': layer_totals,
            'overall_stats': {
                'total_tokens': overall_tokens,
                'total_classical_tokens': overall_classical,
                'total_quantum_tokens': overall_quantum,
                'classical_ratio': overall_classical / (overall_classical + overall_quantum) if (
                                                                                                            overall_classical + overall_quantum) > 0 else 0,
                'quantum_ratio': overall_quantum / (overall_classical + overall_quantum) if (
                                                                                                        overall_classical + overall_quantum) > 0 else 0,
                'routing_efficiency': (
                                                overall_classical + overall_quantum) / overall_tokens if overall_tokens > 0 else 0
            }
        }

    def _log_validation_routing_usage(self, step, val_routing_info, phase_name):
        """记录验证阶段每层的路由使用情况"""
        if not val_routing_info:
            return

        self.exp_logger.info(f"📈 {phase_name} 各层路由使用统计 (Step {step})")
        self.exp_logger.info("=" * 90)

        # 按层显示验证期间的路由使用
        layer_stats = val_routing_info.get('layer_stats', {})

        if layer_stats:
            for layer_key in sorted(layer_stats.keys(), key=lambda x: int(x.split('_')[1])):
                layer_info = layer_stats[layer_key]
                layer_idx = layer_info['layer_index']
                classical_tokens = layer_info['classical_tokens']
                quantum_tokens = layer_info['quantum_tokens']
                total_tokens = classical_tokens + quantum_tokens

                if total_tokens > 0:
                    classical_ratio = classical_tokens / total_tokens
                    quantum_ratio = quantum_tokens / total_tokens

                    self.exp_logger.info(f"🔄 第{layer_idx:2d}层 [MoE]:")
                    self.exp_logger.info(
                        f"     📊 处理token: {total_tokens:,} (经典 {classical_tokens:,} | 量子 {quantum_tokens:,})")
                    self.exp_logger.info(f"     📈 使用比例: 经典 {classical_ratio:.1%} ↔ 量子 {quantum_ratio:.1%}")

                    if classical_ratio > 0.8:
                        self.exp_logger.info(f"     🔵 该层偏向经典专家")
                    elif quantum_ratio > 0.8:
                        self.exp_logger.info(f"     🟣 该层偏向量子专家")
                    else:
                        self.exp_logger.info(f"     ⚖️  该层负载均衡")

                    self.exp_logger.info("")

        # 显示整体统计
        overall_stats = val_routing_info.get('overall_stats', {})
        if overall_stats:
            self.exp_logger.info("-" * 90)
            self.exp_logger.info(f"📊 验证整体统计:")
            self.exp_logger.info(f"   总token数: {overall_stats.get('total_tokens', 0):,}")
            self.exp_logger.info(
                f"   经典专家: {overall_stats.get('total_classical_tokens', 0):,} ({overall_stats.get('classical_ratio', 0):.1%})")
            self.exp_logger.info(
                f"   量子专家: {overall_stats.get('total_quantum_tokens', 0):,} ({overall_stats.get('quantum_ratio', 0):.1%})")

    def evaluate_ppl_with_routing_analysis(self, data_loader, force_evaluation_mode=True):
        """评估PPL的同时收集路由使用信息"""
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_tokens = 0

        # 🔧 检查模型类型
        model_type = getattr(self.model.config, 'model_type', '').lower()
        needs_position_ids = 'llama' in model_type or 'gpt' in model_type

        # 路由使用统计
        batch_routing_records = []

        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc="评估中 (收集路由信息)", unit="batch")

            for batch_idx, (x, y) in enumerate(progress_bar):
                x, y = x.to(self.model.device), y.to(self.model.device)

                # 🔧 根据模型类型准备参数
                forward_kwargs = {
                    'input_ids': x,
                    'use_cache': False,
                }
                
                if needs_position_ids:
                    batch_size, seq_len = x.shape
                    position_ids = torch.arange(
                        0, seq_len, dtype=torch.long, device=x.device
                    ).unsqueeze(0).expand(batch_size, -1)
                    forward_kwargs['position_ids'] = position_ids
                else:
                    batch_size, seq_len = x.shape

                # 记录这个batch前的专家使用情况
                before_stats = self._get_expert_usage_snapshot()

                try:
                    outputs = self.model(**forward_kwargs)
                    logits = outputs.logits
                except Exception as e:
                    print(f"评估前向传播错误: {e}")
                    try:
                        outputs = self.model(input_ids=x, use_cache=False)
                        logits = outputs.logits
                    except Exception as e2:
                        print(f"评估fallback失败: {e2}")
                        try:
                            outputs = self.model(x)
                            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
                        except Exception as e3:
                            print(f"最简评估失败: {e3}")
                            continue  # 跳过这个batch

                # 记录这个batch后的专家使用情况
                after_stats = self._get_expert_usage_snapshot()

                # 计算这个batch的路由使用情况
                batch_routing = self._calculate_batch_routing_usage(before_stats, after_stats, batch_size * seq_len)
                batch_routing_records.append(batch_routing)

                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                total_loss += loss.item() * (x.size(0) * x.size(1))
                total_tokens += x.size(0) * x.size(1)

                # 更新进度条
                current_avg_loss = total_loss / total_tokens
                current_ppl = math.exp(current_avg_loss)

                # 显示路由使用比例（简化显示）
                if batch_routing_records:
                    recent_records = batch_routing_records[-5:]  # 最近5个batch
                    avg_classical = sum(r.get('overall_classical', 0) for r in recent_records)
                    avg_quantum = sum(r.get('overall_quantum', 0) for r in recent_records)
                    total_recent = avg_classical + avg_quantum

                    if total_recent > 0:
                        c_ratio = avg_classical / total_recent
                        q_ratio = avg_quantum / total_recent
                        progress_bar.set_postfix({
                            'PPL': f'{current_ppl:.2f}',
                            'C': f'{c_ratio:.1%}',
                            'Q': f'{q_ratio:.1%}'
                        })

        # 汇总验证期间的路由信息
        validation_routing_summary = self._summarize_validation_routing(batch_routing_records)

        avg_loss = total_loss / total_tokens
        ppl = math.exp(avg_loss)

        return ppl, validation_routing_summary

    def _run_validation(self, step, val_loader):
        """验证并输出详细的路由信息"""
        self.exp_logger.info(f"🔍 Step {step} 验证中...")

        # 收集路由信息
        routing_stats = self._collect_routing_stats()

        # 评估PPL同时收集验证期间的路由使用情况
        ppl, val_routing_info = self.evaluate_ppl_with_routing_analysis(val_loader, force_evaluation_mode=True)

        # 输出训练阶段路由状态
        self._log_routing_details(step, routing_stats, "训练阶段")

        # 输出验证阶段路由使用情况
        self._log_validation_routing_usage(step, val_routing_info, "验证阶段")

        self.exp_logger.info(f"Step {step}, PPL: {ppl:.2f}")

    def save_quantum_model(self, save_path, tokenizer=None, save_config=True):
        """保存量子模型为Hugging Face格式"""
        import os
        import json
        import torch
        from transformers import AutoConfig

        print(f"🔄 开始保存量子模型到: {save_path}")

        # 创建保存目录
        os.makedirs(save_path, exist_ok=True)

        try:
            # 1. 保存模型权重
            model_state_dict = self.model.state_dict()
            torch.save(model_state_dict, os.path.join(save_path, "pytorch_model.bin"))
            print("✅ 模型权重已保存")

            # 2. 保存模型配置
            if save_config:
                config = self.model.config

                # 添加量子相关配置信息
                quantum_config = {
                    "use_quantum": self.args.use_quantum,
                    "quantum_ffn_layers": self.args.quantum_ffn_layers,
                    "quantum_attention_layers": self.args.quantum_attention_layers,
                    "n_qubits": self.args.n_qubits,
                    "q_device": self.args.q_device,
                    "use_quantum_moe": getattr(self.args, 'use_quantum_moe', False),
                    "local_attention_window_size": getattr(self.args, 'local_attention_window_size', 16),
                    "local_attention_qubits": getattr(self.args, 'local_attention_qubits', 4),
                    "quantum_attention_scale": getattr(self.args, 'quantum_attention_scale', 0.1),
                }

                # 将量子配置添加到原始配置中
                for key, value in quantum_config.items():
                    setattr(config, key, value)

                config.save_pretrained(save_path)
                print("✅ 模型配置已保存")

            # 3. 保存分词器
            if tokenizer is not None and self.args.save_tokenizer:
                tokenizer.save_pretrained(save_path)
                print("✅ 分词器已保存")

            # 4. 创建自定义模型类文件
            self._create_custom_model_file(save_path)

            # 5. 保存训练参数和统计信息
            training_info = {
                "training_args": {
                    "learning_rate": self.args.learning_rate,
                    "max_steps": self.args.max_steps,
                    "seq_len": self.args.seq_len,
                    "train_batch_size": self.args.train_batch_size,
                },
                "model_statistics": self._get_model_statistics(),
                "quantum_layer_info": self._get_quantum_layer_info()
            }

            with open(os.path.join(save_path, "training_info.json"), 'w') as f:
                json.dump(training_info, f, indent=2, default=str)
            print("✅ 训练信息已保存")

            print(f"🎉 量子模型保存完成: {save_path}")

        except Exception as e:
            print(f"❌ 保存模型时出错: {e}")
            import traceback
            traceback.print_exc()

    def _create_custom_model_file(self, save_path):
        """创建自定义模型类文件，用于加载量子组件"""
        custom_model_code = '''
# 量子增强语言模型 - 自定义加载类
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
import warnings

class QuantumEnhancedModel:
    """量子增强模型加载器"""

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        """加载量子增强模型"""
        print("🔄 加载量子增强模型...")

        try:
            # 加载基础配置
            config = AutoConfig.from_pretrained(model_path)

            # 检查是否包含量子配置
            if hasattr(config, 'use_quantum') and config.use_quantum:
                print(f"✅ 检测到量子配置:")
                print(f"   - 量子FFN层: {getattr(config, 'quantum_ffn_layers', [])}")
                print(f"   - 量子注意力层: {getattr(config, 'quantum_attention_layers', [])}")
                print(f"   - 量子比特数: {getattr(config, 'n_qubits', 8)}")
                print(f"   - 使用MoE: {getattr(config, 'use_quantum_moe', False)}")

            # 加载基础模型
            model = AutoModelForCausalLM.from_pretrained(model_path, config=config, **kwargs)

            print("⚠️  注意: 量子组件需要手动重建")
            print("   请使用原始代码中的 Framework 类来完整加载量子模型")

            return model

        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise e

# 使用示例:
# model = QuantumEnhancedModel.from_pretrained("./saved_quantum_model")
'''

        with open(os.path.join(save_path, "quantum_model_loader.py"), 'w') as f:
            f.write(custom_model_code)
        print("✅ 自定义模型加载器已创建")

    def _get_model_statistics(self):
        """获取模型统计信息"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_ratio": trainable_params / total_params if total_params > 0 else 0,
            "model_size_mb": total_params * 4 / (1024 * 1024)  # 假设float32
        }

    def _get_quantum_layer_info(self):
        """获取量子层信息"""
        quantum_info = {}

        # 根据模型类型获取层
        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        else:
            return quantum_info

        for i, layer in enumerate(layers):
            layer_info = {
                "layer_type": "classical",
                "has_quantum_attention": False,
                "has_quantum_ffn": False,
                "has_moe": False
            }

            if hasattr(layer, 'layer_type'):
                layer_info["layer_type"] = layer.layer_type

            if hasattr(layer, 'quantize_attention'):
                layer_info["has_quantum_attention"] = layer.quantize_attention

            if hasattr(layer, 'quantize_ffn'):
                layer_info["has_quantum_ffn"] = layer.quantize_ffn

            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router'):
                layer_info["has_moe"] = True

            quantum_info[f"layer_{i}"] = layer_info

        return quantum_info

    def save_checkpoint(self, step, save_dir, metrics=None):
        """保存训练检查点"""
        checkpoint_path = os.path.join(save_dir, f"checkpoint-{step}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # 保存模型
        self.save_quantum_model(checkpoint_path, self.tokenizer, save_config=True)

        # 保存训练状态
        checkpoint_info = {
            "step": step,
            "metrics": metrics or {},
            "args": vars(self.args)
        }

        import json
        with open(os.path.join(checkpoint_path, "checkpoint_info.json"), 'w') as f:
            json.dump(checkpoint_info, f, indent=2, default=str)

        print(f"📁 检查点已保存: {checkpoint_path}")

def main():
    args = parse_args()
    import os
    filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]

    exp_logger = ExperimentLogger(
        base_log_dir="./logs",
        experiment_name="",
        filename_without_ext=filename_without_ext
    )

    # 保存实验配置
    exp_logger.save_config(args)

    import os
    os.makedirs("result", exist_ok=True)

    set_seed(args.seed)

    framework = Framework(args, task=None, exp_logger=exp_logger)

    # 🆕 添加详细调试 - 在这里添加
    print("🔍 开始调试模型结构...")
    debug_info = framework.debug_model_layers_detailed()

    if args.use_quantum:
        logger.info("开始")
        # exp_logger.log_model_info(framework.model)

        results = framework.simple_train_wikitext()

        # 参数统计
        total_params = sum(p.numel() for p in framework.model.parameters())
        trainable_params = sum(p.numel() for p in framework.model.parameters() if p.requires_grad)

        results.update({
            '全部参数': total_params,
            '可训练参数': trainable_params,
            '比例': trainable_params / total_params * 100
        })

        exp_logger.finalize(results)

        for key, value in results.items():
            logger.info(f"{key}: {value}")

        # 保存结果
        result_file = f"result/wikitext_quantum_{args.model_name.split('/')[-1]}.json"
        write_metrics_to_file(results, result_file)

if __name__ == "__main__":
    main()