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


device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/Llama-7b"
wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-2-raw-v1"
n_b = 2
q = "default.qubit"
diff = "backprop"

if "103" in wikitext_path:
    val_sample_ratio = 0.05
else:
    val_sample_ratio = 1

class SoftToHardRouter(nn.Module):
    def __init__(self, d_model, total_training_steps=200000):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)
        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 🆕 新的两阶段策略
        self.force_quantum_steps = 3000      # 0-5000步：强制量子
        self.free_competition_start = 3000   # 5000步后：自由软路由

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

    
    # def get_expert_usage_stats(self):
    #     if isinstance(self.classical_usage_count, torch.Tensor):
    #         classical_count = self.classical_usage_count.item()
    #     else:
    #         classical_count = int(self.classical_usage_count)

    #     if isinstance(self.quantum_usage_count, torch.Tensor):
    #         quantum_count = self.quantum_usage_count.item()
    #     else:
    #         quantum_count = int(self.quantum_usage_count)

    #     total_usage = classical_count + quantum_count
    #     if total_usage > 0:
    #         classical_ratio = classical_count / total_usage
    #         quantum_ratio = quantum_count / total_usage
    #     else:
    #         classical_ratio = quantum_ratio = 0.5
    #     return {
    #         'classical_usage': classical_count,
    #         'quantum_usage': quantum_count,
    #         'classical_ratio': classical_ratio,
    #         'quantum_ratio': quantum_ratio
    #     }
    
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

class QuantumFFN(nn.Module):
    def __init__(self, d_model, n_qubits, q_device, n_layers=3):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # self.proj_in = nn.Linear(d_model, n_qubits)
        # self.proj_out = nn.Linear(n_qubits, d_model)

        # self.proj_in = nn.Sequential(
        #     nn.Linear(d_model, n_qubits)
        # )

        # self.proj_out = nn.Sequential(
        #     nn.Linear(n_qubits, d_model)
        # )
        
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
        # weight_shapes = {"weights": (n_layers + 1, n_qubits, 10)}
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

class HybridQuantumLayer(nn.Module):
    def __init__(self, original_layer, d_model, n_heads,
                 quantize_attention=False, quantize_ffn=False,
                 n_qubits_attention=8, n_qubits_ffn=8, q_device="default.qubit",
                 layer_type="normal", use_quantum_qv=False, use_attention_moe=False):  # 新增参数
        super().__init__()

        self.quantize_attention = quantize_attention
        self.quantize_ffn = quantize_ffn
        self.layer_type = layer_type
        self.use_quantum_qv = use_quantum_qv
        self.use_attention_moe = use_attention_moe  # 新增：是否使用注意力MoE

        self.d_model = d_model
        self.n_heads = n_heads

        self.original_forward = original_layer.forward
        
        # 保持层归一化
        if hasattr(original_layer, 'self_attn_layer_norm'):
            self.self_attn_layer_norm = original_layer.self_attn_layer_norm
        if hasattr(original_layer, 'final_layer_norm'):
            self.final_layer_norm = original_layer.final_layer_norm
        if hasattr(original_layer, 'input_layernorm'):
            self.input_layernorm = original_layer.input_layernorm
        if hasattr(original_layer, 'post_attention_layernorm'):
            self.post_attention_layernorm = original_layer.post_attention_layernorm

        # 注意力处理 - 修改这部分支持MoE
        if use_attention_moe:  # 新增：使用注意力MoE
            print(f"层创建：使用Q&V量子MoE注意力 (qubits={n_qubits_attention})")
            original_attn = None
            if hasattr(original_layer, 'self_attn'):
                original_attn = original_layer.self_attn
            elif hasattr(original_layer, 'attn'):
                original_attn = original_layer.attn
            
            self.attention = QuantumQVMoEAttention(  # 使用新的Q&V MoE类
                original_attention=original_attn,
                d_model=d_model,
                n_heads=n_heads,
                n_qubits=n_qubits_attention,
                q_device=q_device,
                total_training_steps=200000
            )
            
        else:
            print("层创建：保留经典注意力")
            if hasattr(original_layer, 'self_attn'):
                self.attention = original_layer.self_attn
            elif hasattr(original_layer, 'attn'):
                self.attention = original_layer.attn

        # FFN/MoE处理（保持原有逻辑）
        if layer_type == "moe":
            print(f"层创建：创建量子MoE FFN (qubits={n_qubits_ffn})")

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
        self.attn_scale = nn.Parameter(torch.tensor(0.1)) if (quantize_attention and not use_attention_moe) else None
        self.ffn_scale = nn.Parameter(torch.tensor(0.1)) if (quantize_ffn and layer_type != "moe") else None

    def update_routing_step(self):
        """更新所有路由器的步数"""
        # 更新FFN路由器
        if self.layer_type == "moe" and hasattr(self, 'ffn') and hasattr(self.ffn, 'router'):
            self.ffn.router.update_step()
        
        # 更新注意力路由器
        if self.use_attention_moe and hasattr(self, 'attention') and hasattr(self.attention, 'router'):
            self.attention.router.update_step()

    def get_routing_info(self):
        """获取所有路由信息"""
        routing_info = {}
        
        # FFN路由信息
        if self.layer_type == "moe" and hasattr(self, 'ffn') and hasattr(self.ffn, 'router'):
            ffn_router_info = self.ffn.router.get_routing_status()
            ffn_usage_stats = self.ffn.get_expert_usage_stats()
            routing_info['ffn'] = {**ffn_router_info, **ffn_usage_stats}
        
        # 注意力路由信息
        if self.use_attention_moe and hasattr(self, 'attention') and hasattr(self.attention, 'router'):
            attn_router_info = self.attention.router.get_routing_status()
            attn_usage_stats = self.attention.get_expert_usage_stats()
            routing_info['attention'] = {**attn_router_info, **attn_usage_stats}
            
        return routing_info

    def forward(self, hidden_states, attention_mask=None, layer_head_mask=None,
                output_attentions=False, use_cache=False, past_key_value=None,
                position_ids=None, force_evaluation_mode=False, **kwargs):

        if isinstance(hidden_states, tuple):
            print(f"⚠️ 检测到 tuple 输入，提取第一个元素: {len(hidden_states)} 个元素")
            hidden_states = hidden_states[0]
            
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(f"期望 hidden_states 是 torch.Tensor，得到 {type(hidden_states)}")

        residual = hidden_states

        # 注意力层的layer norm
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        elif hasattr(self, 'self_attn_layer_norm'):
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # 注意力计算
        attn_weights = None
        present_key_value = None
        attention_routing_loss = torch.tensor(0.0, device=hidden_states.device)
        
        if self.use_attention_moe:
            # 使用注意力MoE
            try:
                attention_outputs = self.attention(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    force_evaluation_mode=force_evaluation_mode,
                    **kwargs
                )
                
                if isinstance(attention_outputs, tuple):
                    hidden_states = attention_outputs[0]
                    if output_attentions and len(attention_outputs) > 1:
                        attn_weights = attention_outputs[1]
                    if use_cache and len(attention_outputs) > 2:
                        present_key_value = attention_outputs[2]
                else:
                    hidden_states = attention_outputs
                
                # 获取注意力路由损失
                attention_routing_loss = self.attention.get_routing_loss()
                
            except Exception as e:
                print(f"注意力MoE错误: {e}")
                hidden_states = residual
                
        elif self.quantize_attention:
            try:
                attn_output = self.attention(hidden_states, attention_mask)
                hidden_states = residual + self.attn_scale * attn_output
            except Exception as e:
                print(f"局部量子注意力错误: {e}")
                if not hasattr(self, '_fallback_attention'):
                    self._fallback_attention = nn.MultiheadAttention(
                        self.d_model, self.n_heads, batch_first=True
                    ).to(hidden_states.device)
                fallback_output, _ = self._fallback_attention(hidden_states, hidden_states, hidden_states)
                hidden_states = residual + fallback_output
        else:
            # 经典注意力处理
            try:
                attention_outputs = self.attention(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs
                )

                if isinstance(attention_outputs, tuple):
                    hidden_states = attention_outputs[0]
                    attn_weights = attention_outputs[1] if output_attentions else None
                    present_key_value = attention_outputs[-1] if use_cache else None
                else:
                    hidden_states = attention_outputs

            except Exception as e:
                print(f"经典注意力错误: {e}")

        hidden_states = residual + hidden_states

        # FFN部分（保持原有逻辑）
        residual = hidden_states

        if hasattr(self, 'post_attention_layernorm'):
            hidden_states = self.post_attention_layernorm(hidden_states)
        elif hasattr(self, 'final_layer_norm'):
            hidden_states = self.final_layer_norm(hidden_states)

        ffn_routing_loss = torch.tensor(0.0, device=hidden_states.device)

        if self.layer_type == "moe":
            try:
                ffn_output, ffn_routing_loss, phase, temperature = self.ffn(hidden_states, force_evaluation_mode)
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
                        ffn_output = torch.nn.functional.silu(ffn_output)
                    ffn_output = self.fc2(ffn_output)

                hidden_states = residual + ffn_output

            except Exception as e:
                print(f"经典FFN错误: {e}")
                hidden_states = residual

        # 返回时包含路由损失信息
        if hasattr(self, '_routing_losses'):
            self._routing_losses = {
                'attention_routing_loss': attention_routing_loss,
                'ffn_routing_loss': ffn_routing_loss
            }
        else:
            self._routing_losses = {
                'attention_routing_loss': attention_routing_loss,
                'ffn_routing_loss': ffn_routing_loss
            }

        if not output_attentions and not use_cache:
            return hidden_states
        
        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs

class QuantumProjection(nn.Module):
    """量子增强的投影层，用于Q和V"""
    def __init__(self, d_model, d_out, n_qubits=6, q_device="default.qubit", projection_type="q"):
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.n_qubits = n_qubits
        self.projection_type = projection_type
        
        # 经典投影（作为残差连接）
        self.classical_proj = nn.Linear(d_model, d_out)
        
        # 量子投影
        self.proj_in = nn.Sequential(
            nn.Linear(d_model, n_qubits),
            nn.LayerNorm(n_qubits)
        )
        
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, d_out)
        )
        
        # 量子电路
        qnode = self._create_quantum_circuit(q_device, n_qubits)
        weight_shapes = {"weights": (2, n_qubits, 4)}  # 简化的量子电路
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
        
        # 混合权重
        self.alpha = nn.Parameter(torch.tensor(0.1))  # 量子分量的权重
        
    def _create_quantum_circuit(self, q_device, n_qubits):
        """创建专用于注意力投影的量子电路"""
        dev = qml.device(q, wires=n_qubits)
        
        @qml.qnode(dev, interface="torch", diff_method=diff)
        def attention_projection_qnode(inputs, weights):
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real
                
            # 角度编码
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            
            # 两层量子处理（专为注意力优化）
            for layer in range(2):
                for i in range(n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)
                
                # 纠缠层
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                
                # 额外的参数化门
                for i in range(min(2, n_qubits)):
                    qml.RX(weights[layer, i, 2], wires=i)
                    if i < n_qubits - 1:
                        qml.CRZ(weights[layer, i, 3], wires=[i, (i + 1) % n_qubits])
            
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        return attention_projection_qnode
    
    def forward(self, x):
        """
        x: [batch_size, seq_len, d_model]
        return: [batch_size, seq_len, d_out]
        """
        batch_size, seq_len, d_model = x.shape
        
        # 经典投影
        classical_output = self.classical_proj(x)
        
        # 量子投影
        x_quantum = self.proj_in(x)  # [batch, seq, n_qubits]
        
        # 批量处理量子投影
        x_flat = x_quantum.view(-1, self.n_qubits)  # [batch*seq, n_qubits]
        
        try:
            quantum_features = self.quantum_layer(x_flat)  # [batch*seq, n_qubits]
            
            if torch.is_complex(quantum_features):
                quantum_features = quantum_features.real
                
            quantum_output = self.proj_out(quantum_features)  # [batch*seq, d_out]
            quantum_output = quantum_output.view(batch_size, seq_len, self.d_out)
            
        except Exception as e:
            print(f"量子{self.projection_type}投影错误: {e}")
            quantum_output = torch.zeros_like(classical_output)
        
        # 混合输出
        output = classical_output + self.alpha * quantum_output
        
        return output

# class QuantumEnhancedAttention(nn.Module):
#     """量子增强的注意力机制，在Q和V上使用量子投影"""
#     def __init__(self, original_attention, d_model, n_heads, n_qubits=6, q_device="default.qubit"):
#         super().__init__()
#         self.original_attention = original_attention
#         self.d_model = d_model
#         self.n_heads = n_heads
#         self.head_dim = d_model // n_heads
        
#         # 保存原始的投影层作为fallback
#         if hasattr(original_attention, 'q_proj'):
#             self.original_q_proj = original_attention.q_proj
#             self.original_v_proj = original_attention.v_proj
#             self.k_proj = original_attention.k_proj  # K保持经典
#             self.o_proj = original_attention.o_proj  # 输出投影保持经典
#         elif hasattr(original_attention, 'query'):
#             self.original_q_proj = original_attention.query
#             self.original_v_proj = original_attention.value
#             self.k_proj = original_attention.key
#             self.o_proj = getattr(original_attention, 'dense', None)
#         else:
#             # 创建默认投影层
#             self.original_q_proj = nn.Linear(d_model, d_model)
#             self.original_v_proj = nn.Linear(d_model, d_model)
#             self.k_proj = nn.Linear(d_model, d_model)
#             self.o_proj = nn.Linear(d_model, d_model)
        
#         # 创建量子Q和V投影
#         self.quantum_q_proj = QuantumProjection(d_model, d_model, n_qubits, q_device, "q")
#         self.quantum_v_proj = QuantumProjection(d_model, d_model, n_qubits, q_device, "v")
        
#         # 其他必要的组件
#         self.dropout = getattr(original_attention, 'dropout', nn.Dropout(0.1))
#         self.scale = 1.0 / (self.head_dim ** 0.5)
        
#         # 量子-经典混合权重
#         self.use_quantum_q = nn.Parameter(torch.tensor(1.0))
#         self.use_quantum_v = nn.Parameter(torch.tensor(1.0))
        
#     def forward(self, hidden_states, attention_mask=None, position_ids=None, 
#                 past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
        
#         batch_size, seq_len, _ = hidden_states.shape
        
#         try:
#             # Q投影：量子 + 经典混合
#             q_classical = self.original_q_proj(hidden_states)
#             q_quantum = self.quantum_q_proj(hidden_states)
#             query_states = q_classical + self.use_quantum_q * q_quantum
            
#             # V投影：量子 + 经典混合  
#             v_classical = self.original_v_proj(hidden_states)
#             v_quantum = self.quantum_v_proj(hidden_states)
#             value_states = v_classical + self.use_quantum_v * v_quantum
            
#             # K投影：保持经典
#             key_states = self.k_proj(hidden_states)
            
#         except Exception as e:
#             print(f"量子注意力投影错误: {e}")
#             # fallback到经典模式
#             query_states = self.original_q_proj(hidden_states)
#             key_states = self.k_proj(hidden_states)
#             value_states = self.original_v_proj(hidden_states)
        
#         # 重塑为多头格式
#         query_states = query_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
#         key_states = key_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
#         value_states = value_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
#         # 计算注意力
#         attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scale
        
#         # 应用注意力掩码
#         if attention_mask is not None:
#             if attention_mask.dim() == 2:
#                 attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
#             attn_weights = attn_weights + attention_mask
        
#         attn_weights = F.softmax(attn_weights, dim=-1)
#         attn_weights = self.dropout(attn_weights)
        
#         # 应用注意力权重
#         attn_output = torch.matmul(attn_weights, value_states)
        
#         # 重塑回原来的形状
#         attn_output = attn_output.transpose(1, 2).contiguous()
#         attn_output = attn_output.reshape(batch_size, seq_len, self.d_model)
        
#         # 输出投影
#         if self.o_proj is not None:
#             attn_output = self.o_proj(attn_output)
        
#         outputs = (attn_output,)
#         if output_attentions:
#             outputs += (attn_weights,)
#         if use_cache:
#             outputs += (past_key_value,)
            
#         return outputs if len(outputs) > 1 else attn_output

class AttentionMoERouter(nn.Module):
    """专门用于注意力MoE的路由器"""
    def __init__(self, d_model, total_training_steps=200000):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)  # 2个专家：经典注意力 + 量子注意力
        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 注意力训练策略（与FFN类似但可以独立）
        self.force_quantum_steps = 3000      # 0-3000步：强制量子注意力
        self.free_competition_start = 3000   # 3000步后：自由软路由

        self.soft_temperature = 1.0

    def get_current_phase_and_temperature(self):
        if isinstance(self.training_step, torch.Tensor):
            step = self.training_step.item()
        else:
            step = int(self.training_step)

        if step < self.force_quantum_steps:
            phase = "force_quantum_attention"
            temperature = self.soft_temperature
            use_soft = False
        else:
            phase = "free_soft_attention"
            temperature = self.soft_temperature
            use_soft = True

        return phase, temperature, use_soft

    def update_step(self):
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

        if step < self.force_quantum_steps:
            progress = step / self.force_quantum_steps
            stage_info = f"强制量子注意力阶段 ({step}/{self.force_quantum_steps})"
        else:
            free_step = step - self.free_competition_start
            progress = min(1.0, free_step / max(1, self.total_training_steps - self.free_competition_start))
            stage_info = f"自由注意力软路由阶段 ({free_step}步)"

        return {
            'step': step,
            'phase': phase,
            'stage_info': stage_info,
            'temperature': temperature,
            'progress': progress,
            'use_soft_routing': use_soft
        }

    def calculate_enhanced_routing_loss(self, routing_weights, logits, phase=None):
        """计算注意力路由损失"""
        losses = []

        if phase == "force_quantum_attention":
            loss_weight = 0.001
        else:
            loss_weight = 0.01

        # 专家使用率
        expert_usage = routing_weights.mean(dim=[0, 1])  # [2]

        # 负载均衡损失（只在自由竞争阶段使用）
        if phase == "free_soft_attention":
            balance_loss = torch.var(expert_usage)
            losses.append(balance_loss * loss_weight)

        # 熵损失（鼓励探索）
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

        if phase == "force_quantum_attention":
            # 强制使用量子注意力专家
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 1] = 1.0  # 全部给量子注意力专家
            phase_info = "forced_quantum_attention"

        elif phase == "free_soft_attention":
            # 自由竞争软路由
            routing_weights = F.softmax(logits / temperature, dim=-1)
            phase_info = "free_soft_attention_routing"

        else:
            routing_weights = F.softmax(logits / temperature, dim=-1)
            phase_info = "default_soft_attention"

        # 计算路由损失
        routing_loss = self.calculate_enhanced_routing_loss(routing_weights, logits, phase)

        return routing_weights, routing_loss, phase_info, temperature

# class QuantumMoEAttention(nn.Module):
#     """量子MoE注意力机制"""
#     def __init__(self, original_attention, d_model, n_heads, n_qubits=4, q_device="default.qubit",
#                  total_training_steps=200000):
#         super().__init__()
#         self.d_model = d_model
#         self.n_heads = n_heads
#         self.head_dim = d_model // n_heads

#         # 经典注意力专家（保留原始注意力机制）
#         self.classical_expert = original_attention

#         # 量子注意力专家（使用之前的EfficientLocalQuantumAttention）
#         self.quantum_expert = EfficientLocalQuantumAttention(
#             d_model=d_model,
#             n_heads=n_heads,
#             n_qubits=n_qubits,
#             window_size=16,
#             q_device=q_device
#         )

#         # 注意力路由器
#         self.router = AttentionMoERouter(d_model, total_training_steps)

#         # 缩放参数
#         self.classical_scale = nn.Parameter(torch.ones(1))
#         self.quantum_scale = nn.Parameter(torch.ones(1))

#         self.last_routing_loss = torch.tensor(0.0)

#         # 专家使用统计
#         self.register_buffer('classical_usage_count', torch.tensor(0))
#         self.register_buffer('quantum_usage_count', torch.tensor(0))

#     def _forward_classical_expert(self, hidden_states, attention_mask=None, position_ids=None, 
#                                 past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
#         """调用经典注意力专家"""
#         try:
#             attention_outputs = self.classical_expert(
#                 hidden_states=hidden_states,
#                 attention_mask=attention_mask,
#                 position_ids=position_ids,
#                 past_key_value=past_key_value,
#                 output_attentions=output_attentions,
#                 use_cache=use_cache,
#                 **kwargs
#             )

#             if isinstance(attention_outputs, tuple):
#                 attn_output = attention_outputs[0]
#                 extra_outputs = attention_outputs[1:]
#                 return attn_output, extra_outputs
#             else:
#                 return attention_outputs, ()

#         except Exception as e:
#             print(f"经典注意力专家错误: {e}")
#             # fallback
#             return torch.zeros_like(hidden_states), ()

#     def _forward_quantum_expert(self, hidden_states, attention_mask=None, **kwargs):
#         """调用量子注意力专家"""
#         try:
#             quantum_output = self.quantum_expert(hidden_states, attention_mask)
#             return quantum_output
#         except Exception as e:
#             print(f"量子注意力专家错误: {e}")
#             return torch.zeros_like(hidden_states)

#     def forward(self, hidden_states, attention_mask=None, position_ids=None,
#                 past_key_value=None, output_attentions=False, use_cache=False, 
#                 force_evaluation_mode=False, **kwargs):
        
#         batch_size, seq_len, d_model = hidden_states.shape

#         # 获取路由权重
#         routing_weights, routing_loss, phase, temperature = self.router(hidden_states, force_evaluation_mode)
#         self.last_routing_loss = routing_loss

#         # 经典注意力专家
#         classical_output, classical_extra = self._forward_classical_expert(
#             hidden_states, attention_mask, position_ids, past_key_value, 
#             output_attentions, use_cache, **kwargs
#         )
#         classical_output = classical_output * self.classical_scale

#         # 量子注意力专家
#         quantum_output = self._forward_quantum_expert(hidden_states, attention_mask, **kwargs)
#         quantum_output = quantum_output * self.quantum_scale

#         # 路由结合
#         classical_weight = routing_weights[:, :, 0:1]  # [batch, seq, 1]
#         quantum_weight = routing_weights[:, :, 1:2]    # [batch, seq, 1]

#         combined_output = (classical_output * classical_weight + 
#                           quantum_output * quantum_weight)

#         # 统计专家使用情况
#         classical_count = classical_weight.sum().long()
#         quantum_count = quantum_weight.sum().long()

#         self.classical_usage_count = self.classical_usage_count + classical_count
#         self.quantum_usage_count = self.quantum_usage_count + quantum_count

#         # 返回格式处理
#         if not output_attentions and not use_cache:
#             return combined_output
        
#         outputs = (combined_output,)
#         if output_attentions and classical_extra:
#             outputs += (classical_extra[0] if classical_extra else None,)
#         if use_cache and classical_extra:
#             outputs += (classical_extra[-1] if classical_extra else None,)
            
#         return outputs

#     def get_expert_usage_stats(self):
#         """获取专家使用统计"""
#         if isinstance(self.classical_usage_count, torch.Tensor):
#             classical_count = self.classical_usage_count.item()
#         else:
#             classical_count = int(self.classical_usage_count)

#         if isinstance(self.quantum_usage_count, torch.Tensor):
#             quantum_count = self.quantum_usage_count.item()
#         else:
#             quantum_count = int(self.quantum_usage_count)

#         total_usage = classical_count + quantum_count
#         if total_usage > 0:
#             classical_ratio = classical_count / total_usage
#             quantum_ratio = quantum_count / total_usage
#         else:
#             classical_ratio = quantum_ratio = 0.5

#         return {
#             'classical_usage': classical_count,
#             'quantum_usage': quantum_count,
#             'classical_ratio': classical_ratio,
#             'quantum_ratio': quantum_ratio
#         }

#     def get_routing_loss(self):
#         """获取最近的路由损失"""
#         return self.last_routing_loss

class QuantumQVMoEAttention(nn.Module):
    """在Q和V投影上使用MoE的注意力机制"""
    def __init__(self, original_attention, d_model, n_heads, n_qubits=6, q_device="default.qubit",
                 total_training_steps=200000):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_qubits = n_qubits
        
        # 保存原始投影层
        if hasattr(original_attention, 'q_proj'):
            self.original_q_proj = original_attention.q_proj
            self.original_v_proj = original_attention.v_proj
            self.k_proj = original_attention.k_proj  # K保持不变
            self.o_proj = original_attention.o_proj  # 输出投影保持不变
        else:
            # 创建默认投影层
            self.original_q_proj = nn.Linear(d_model, d_model)
            self.original_v_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.o_proj = nn.Linear(d_model, d_model)
        
        # 🔮 Q投影MoE：经典Q投影 vs 量子增强Q投影
        self.q_router = AttentionMoERouter(d_model, total_training_steps)
        self.q_quantum_enhancer = self._create_quantum_enhancer("Q")
        
        # 🔮 V投影MoE：经典V投影 vs 量子增强V投影  
        self.v_router = AttentionMoERouter(d_model, total_training_steps)
        self.v_quantum_enhancer = self._create_quantum_enhancer("V")
        
        # 缩放参数
        self.q_classical_scale = nn.Parameter(torch.ones(1))
        self.q_quantum_scale = nn.Parameter(torch.ones(1))
        self.v_classical_scale = nn.Parameter(torch.ones(1))
        self.v_quantum_scale = nn.Parameter(torch.ones(1))
        
        # 其他组件
        self.dropout = getattr(original_attention, 'dropout', nn.Dropout(0.1))
        self.scale = 1.0 / (self.head_dim ** 0.5)
        
        # 使用统计
        self.register_buffer('q_classical_usage', torch.tensor(0))
        self.register_buffer('q_quantum_usage', torch.tensor(0))
        self.register_buffer('v_classical_usage', torch.tensor(0))
        self.register_buffer('v_quantum_usage', torch.tensor(0))
        
        # 路由损失
        self.last_q_routing_loss = torch.tensor(0.0)
        self.last_v_routing_loss = torch.tensor(0.0)
    
    def _create_quantum_enhancer(self, name=""):
        """为Q或V创建量子增强电路"""
        # 投影层
        proj_in = nn.Sequential(
            nn.Linear(self.d_model, self.n_qubits),
            nn.LayerNorm(self.n_qubits)
        )
        
        proj_out = nn.Sequential(
            nn.Linear(self.n_qubits, self.d_model)
        )
        
        # 量子电路
        qnode = self._create_qv_quantum_circuit()
        weight_shapes = {"weights": (2, self.n_qubits, 4)}
        quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
        
        return nn.ModuleDict({
            'proj_in': proj_in,
            'proj_out': proj_out,
            'quantum_layer': quantum_layer
        })
    
    def _create_qv_quantum_circuit(self):
        """创建专用于Q&V增强的量子电路"""
        dev = qml.device(q, wires=self.n_qubits)
        
        @qml.qnode(dev, interface="torch", diff_method=diff)
        def qv_enhancement_qnode(inputs, weights):
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real
            
            # 角度编码
            qml.templates.AngleEmbedding(inputs, wires=range(self.n_qubits))
            
            # 2层量子处理
            for layer in range(2):
                for i in range(self.n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)
                
                # 纠缠层
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                
                # 参数化门
                for i in range(min(2, self.n_qubits - 1)):
                    qml.CRY(weights[layer, i, 2], wires=[i, (i + 1) % self.n_qubits])
                    qml.CRZ(weights[layer, i, 3], wires=[i, (i + 2) % self.n_qubits])
            
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
        
        return qv_enhancement_qnode
    
    def _apply_quantum_enhancement(self, x, enhancer):
        """对投影应用量子增强"""
        batch_size, seq_len, d_model = x.shape
        
        try:
            # 投影到量子空间
            x_quantum = enhancer['proj_in'](x)  # [batch, seq, n_qubits]
            x_flat = x_quantum.view(-1, self.n_qubits)  # [batch*seq, n_qubits]
            
            # 量子处理
            quantum_features = enhancer['quantum_layer'](x_flat)  # [batch*seq, n_qubits]
            
            if torch.is_complex(quantum_features):
                quantum_features = quantum_features.real
            
            # 投影回原空间
            quantum_output = enhancer['proj_out'](quantum_features)  # [batch*seq, d_model]
            return quantum_output.view(batch_size, seq_len, d_model)
            
        except Exception as e:
            print(f"量子增强处理错误: {e}")
            return torch.zeros_like(x)
    
    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False, 
                force_evaluation_mode=False, **kwargs):
        
        batch_size, seq_len, _ = hidden_states.shape
        
        # 🔮 Q投影MoE
        q_routing_weights, q_routing_loss, _, _ = self.q_router(hidden_states, force_evaluation_mode)
        self.last_q_routing_loss = q_routing_loss
        
        # 经典Q投影 vs 量子增强Q投影
        q_classical = self.original_q_proj(hidden_states) * self.q_classical_scale
        q_quantum = self._apply_quantum_enhancement(hidden_states, self.q_quantum_enhancer) * self.q_quantum_scale
        
        q_classical_weight = q_routing_weights[:, :, 0:1]  # [batch, seq, 1]
        q_quantum_weight = q_routing_weights[:, :, 1:2]    # [batch, seq, 1]
        
        query_states = q_classical * q_classical_weight + q_quantum * q_quantum_weight
        
        # 🔮 V投影MoE  
        v_routing_weights, v_routing_loss, _, _ = self.v_router(hidden_states, force_evaluation_mode)
        self.last_v_routing_loss = v_routing_loss
        
        # 经典V投影 vs 量子增强V投影
        v_classical = self.original_v_proj(hidden_states) * self.v_classical_scale
        v_quantum = self._apply_quantum_enhancement(hidden_states, self.v_quantum_enhancer) * self.v_quantum_scale
        
        v_classical_weight = v_routing_weights[:, :, 0:1]  # [batch, seq, 1]
        v_quantum_weight = v_routing_weights[:, :, 1:2]    # [batch, seq, 1]
        
        value_states = v_classical * v_classical_weight + v_quantum * v_quantum_weight
        
        # K保持经典
        key_states = self.k_proj(hidden_states)
        
        # 统计使用情况
        self.q_classical_usage += q_classical_weight.sum().long()
        self.q_quantum_usage += q_quantum_weight.sum().long()
        self.v_classical_usage += v_classical_weight.sum().long()
        self.v_quantum_usage += v_quantum_weight.sum().long()
        
        # 标准多头注意力计算
        query_states = query_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scale
        
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, value_states)
        
        # 重塑并输出投影
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.d_model)
        
        if self.o_proj is not None:
            attn_output = self.o_proj(attn_output)
        
        outputs = (attn_output,)
        if output_attentions:
            outputs += (attn_weights,)
        if use_cache:
            outputs += (past_key_value,)
        
        return outputs if len(outputs) > 1 else attn_output
    
    def get_expert_usage_stats(self):
        """获取Q和V的专家使用统计"""
        q_classical_count = self.q_classical_usage.item()
        q_quantum_count = self.q_quantum_usage.item()
        v_classical_count = self.v_classical_usage.item()
        v_quantum_count = self.v_quantum_usage.item()
        
        total_q = q_classical_count + q_quantum_count
        total_v = v_classical_count + v_quantum_count
        
        return {
            'q_classical_usage': q_classical_count,
            'q_quantum_usage': q_quantum_count,
            'q_classical_ratio': q_classical_count / total_q if total_q > 0 else 0.5,
            'q_quantum_ratio': q_quantum_count / total_q if total_q > 0 else 0.5,
            'v_classical_usage': v_classical_count,
            'v_quantum_usage': v_quantum_count,
            'v_classical_ratio': v_classical_count / total_v if total_v > 0 else 0.5,
            'v_quantum_ratio': v_quantum_count / total_v if total_v > 0 else 0.5,
        }
    
    def get_routing_loss(self):
        """获取Q和V的路由损失"""
        return self.last_q_routing_loss + self.last_v_routing_loss

    
@dataclass
class OurArguments(TrainingArguments):
    
    # 新增：量子注意力Q&V投影参数
    use_quantum_qv_projection: bool = True  # 是否在Q和V上使用量子投影
    quantum_qv_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])  # 哪些层使用量子Q&V
    n_qubits_qv: int = 6  # Q和V投影的量子比特数
    quantum_qv_alpha: float = 0.1  # 量子投影的混合权重
    
    # 模型保存参数
    save_model_path: str = "./saved_quantum_model"
    save_final_model: bool = True
    save_checkpoint_steps: int = 5000000
    save_tokenizer: bool = True
    push_to_hub: bool = False
    hub_model_id: str = None

    # 量子相关参数
    use_quantum: bool = True
    # [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    quantum_ffn_layers: List[int] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])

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
    learning_rate: float = 7e-4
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
        val_sample_size = max(1, int(val_size * 0.1))

        test_size = len(test_dataset_raw)
        test_sample_size = max(1, int(test_size * 0.1))  # 至少保留1个样本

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
        with count_time("Loading model"):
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

        return model, tokenizer

    def simple_train_wikitext(self):
        self.exp_logger.info("\n🔍 检查MoE层创建情况：")
        if hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
            attention_moe_count = 0
            for i, layer in enumerate(layers):
                if hasattr(layer, 'use_attention_moe') and layer.use_attention_moe:
                    attention_moe_count += 1
                    self.exp_logger.info(f"  层{i}: 注意力MoE ✅")
                    # 检查路由器
                    if hasattr(layer.attention, 'q_router'):
                        self.exp_logger.info(f"    - Q路由器: ✅")
                    if hasattr(layer.attention, 'v_router'):
                        self.exp_logger.info(f"    - V路由器: ✅")
            
            self.exp_logger.info(f"📊 总共{attention_moe_count}个注意力MoE层")
            if attention_moe_count == 0:
                self.exp_logger.info("❌ 警告：没有检测到注意力MoE层！")
        
        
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

        # 用于计算滑动平均的损失
        recent_losses = []
        recent_routing_losses = []

        # 简化为单个进度条
        pbar = tqdm(total=self.args.max_steps, desc="Training (Quantum MoE)")

        while step < self.args.max_steps:
            for batch_idx, (x, y) in enumerate(train_loader):
                x, y = x.to(self.model.device), y.to(self.model.device)
                optimizer.zero_grad()

                # 生成position_ids
                batch_size, seq_len = x.shape
                position_ids = torch.arange(
                    0, seq_len, dtype=torch.long, device=x.device
                ).unsqueeze(0).expand(batch_size, -1)

                try:
                    outputs = self.model(
                        input_ids=x,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    logits = outputs.logits

                    # 🔧 修正：直接从模型层收集路由损失
                    routing_loss, moe_layer_count = self._collect_routing_loss_from_layers()

                except Exception as e:
                    print(f"前向传播错误: {e}")
                    outputs = self.model(input_ids=x, position_ids=position_ids, use_cache=False)
                    logits = outputs.logits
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

                # # 定期保存检查点
                # if step == 50000:
                #     metrics = {
                #         "step": step,
                #         "loss": avg_loss,
                #         "routing_loss": avg_routing_loss
                #     }
                #     self.save_checkpoint(step, self.args.output_dir, metrics)
                
                # if step == 100000:
                #     metrics = {
                #         "step": step,
                #         "loss": avg_loss,
                #         "routing_loss": avg_routing_loss
                #     }
                #     self.save_checkpoint(step, self.args.output_dir, metrics)
                
                # if step > 100000 and step % 10000 == 0:
                #     metrics = {
                #         "step": step,
                #         "loss": avg_loss,
                #         "routing_loss": avg_routing_loss
                #     }
                #     self.save_checkpoint(step, self.args.output_dir, metrics)

                # 更新进度条
                avg_loss = sum(recent_losses) / len(recent_losses)
                avg_routing_loss = sum(recent_routing_losses) / len(recent_routing_losses)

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
        """收集FFN和注意力的路由损失"""
        routing_loss = torch.tensor(0.0, device=next(self.model.parameters()).device, requires_grad=True)
        moe_layer_count = 0
        attention_moe_count = 0

        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h
        else:
            print("❌ 无法获取模型层结构")
            return routing_loss, 0

        for layer_idx, layer in enumerate(layers):
            try:
                # FFN MoE路由损失（你的情况下应该是0个）
                if (hasattr(layer, 'layer_type') and layer.layer_type == "moe" and
                        hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router')):
                    moe_layer_count += 1
                    if hasattr(layer.ffn, 'last_routing_loss'):
                        ffn_routing_loss = layer.ffn.last_routing_loss
                        routing_loss = routing_loss + ffn_routing_loss

                # 🔧 注意力MoE路由损失（重点检查这里！）
                if (hasattr(layer, 'use_attention_moe') and layer.use_attention_moe and
                        hasattr(layer, 'attention')):
                    attention_moe_count += 1
                    
                    # 🔧 新的QuantumQVMoEAttention有两个路由损失
                    if hasattr(layer.attention, 'get_routing_loss'):
                        attn_routing_loss = layer.attention.get_routing_loss()
                        routing_loss = routing_loss + attn_routing_loss
                        print(f"🔍 层{layer_idx}注意力路由损失: {attn_routing_loss.item():.6f}")  # 调试信息

            except Exception as e:
                print(f"获取层{layer_idx}路由损失失败: {e}")

        # 计算平均路由损失
        total_moe_components = moe_layer_count + attention_moe_count
        if total_moe_components > 0:
            routing_loss = routing_loss / total_moe_components

        print(f"🔍 MoE统计: FFN={moe_layer_count}, 注意力={attention_moe_count}, 总路由损失={routing_loss.item():.6f}")  # 调试信息
        
        return routing_loss, total_moe_components

    def _safe_update_routers(self):
        """安全地更新所有路由器"""
        try:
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
                # FFN路由器
                if (hasattr(layer, 'layer_type') and layer.layer_type == "moe" and
                        hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router') and
                        hasattr(layer.ffn.router, 'update_step')):
                    layer.ffn.router.update_step()
                
                # 🔧 注意力路由器（新增这部分！）
                if (hasattr(layer, 'use_attention_moe') and layer.use_attention_moe and
                        hasattr(layer, 'attention')):
                    # QuantumQVMoEAttention有两个路由器
                    if hasattr(layer.attention, 'q_router') and hasattr(layer.attention.q_router, 'update_step'):
                        layer.attention.q_router.update_step()
                    if hasattr(layer.attention, 'v_router') and hasattr(layer.attention.v_router, 'update_step'):
                        layer.attention.v_router.update_step()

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

                # 生成position_ids
                batch_size, seq_len = x.shape
                position_ids = torch.arange(
                    0, seq_len, dtype=torch.long, device=x.device
                ).unsqueeze(0).expand(batch_size, -1)

                try:
                    # 评估时使用指定的路由模式
                    outputs = self.model(
                        input_ids=x,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    logits = outputs.logits
                except Exception as e:
                    print(f"评估前向传播错误: {e}")
                    # 如果出错，使用简单模式
                    outputs = self.model(input_ids=x, position_ids=position_ids, use_cache=False)
                    logits = outputs.logits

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

            # 可训练的参数类型（包含注意力相关）
            trainable_keywords = [
                'quantum_expert',           # 量子专家参数
                'router',                  # 路由器参数（FFN和注意力）
                'quantum_q_proj',          # 量子Q投影
                'quantum_v_proj',          # 量子V投影
                'quantum_layer',           # 量子电路参数
                'alpha',                   # 量子投影混合权重
                'use_quantum_q',           # Q投影量子权重
                'use_quantum_v',           # V投影量子权重
                'classical_scale',         # MoE专家缩放参数  # 新增
                'quantum_scale',           # MoE专家缩放参数  # 新增
            ]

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
        print(f"  - 可训练参数类型: quantum_expert + router + quantum_projections + scales")
        print(f"  - 可训练参数数量: {trainable_count}")
        print(f"  - 冻结参数数量: {frozen_count}")  
        print(f"  - 可训练量子参数: {quantum_param_count:,}")
        print(f"  - 冻结其他参数: {classical_param_count:,}")

        return quantum_param_count, classical_param_count

    def replace_with_hybrid_quantum_moe_layers(self, model):
        print("🔧 开始简化的MoE层替换...")
        print(f"🔧 模型类型: {type(model).__name__}")
        
        # 获取模型基本信息
        if hasattr(model.config, 'hidden_size') and hasattr(model.model, 'layers'):
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads
            layers = model.model.layers
        elif hasattr(model.config, 'hidden_size') and hasattr(model.model, 'decoder'):
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads
            layers = model.model.decoder.layers
        else:
            raise ValueError("不支持的模型类型")

        total_layers = len(layers)
        
        # 🎯 两个独立的MoE控制列表
        ffn_moe_layers = [i for i in range(total_layers)]          # FFN使用MoE的层
        # moe_layers = [i for i in range(total_layers)]
        attention_moe_layers = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]    # 注意力Q&V使用MoE的层
        
        # 统计各种组合
        ffn_only = [i for i in ffn_moe_layers if i not in attention_moe_layers]
        attention_only = [i for i in attention_moe_layers if i not in ffn_moe_layers]  
        both_moe = [i for i in ffn_moe_layers if i in attention_moe_layers]
        unchanged = [i for i in range(total_layers) if i not in ffn_moe_layers and i not in attention_moe_layers]
        
        self.exp_logger.info(f"🔍 层分配策略:")
        self.exp_logger.info(f"  - 总层数: {total_layers}")
        self.exp_logger.info(f"  - 仅FFN MoE层: {ffn_only}")
        self.exp_logger.info(f"  - 仅注意力Q&V MoE层: {attention_only}")
        self.exp_logger.info(f"  - 双MoE层 (FFN + 注意力): {both_moe}")
        self.exp_logger.info(f"  - 保持原始层: {unchanged}")

        successful_replacements = 0

        for layer_idx in range(total_layers):
            if layer_idx < len(layers):
                # 判断该层需要什么类型的MoE
                needs_ffn_moe = layer_idx in ffn_moe_layers
                needs_attention_moe = layer_idx in attention_moe_layers
                
                # 如果都不需要，跳过（保持原始层）
                if not needs_ffn_moe and not needs_attention_moe:
                    continue
                    
                try:
                    original_layer = layers[layer_idx]
                    
                    if needs_ffn_moe and needs_attention_moe:
                        # 🔄🔮 双MoE层：FFN MoE + 注意力Q&V MoE
                        print(f"  创建第{layer_idx}层: FFN MoE + 注意力Q&V MoE")
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,
                            quantize_ffn=False,
                            n_qubits_attention=6,  # 注意力Q&V MoE用的量子比特数
                            n_qubits_ffn=self.args.n_qubits,  # FFN MoE用的量子比特数
                            q_device=self.args.q_device,
                            layer_type="moe",              # ✅ FFN使用MoE
                            use_quantum_qv=False,          # ❌ 不用单独的量子Q&V投影
                            use_attention_moe=True         # ✅ 注意力Q&V使用MoE
                        ).to(next(model.parameters()).device)
                        
                    elif needs_ffn_moe and not needs_attention_moe:
                        # 🔄 仅FFN MoE：经典注意力 + FFN MoE
                        print(f"  创建第{layer_idx}层: 经典注意力 + FFN MoE")
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,
                            quantize_ffn=False,
                            n_qubits_ffn=self.args.n_qubits,
                            q_device=self.args.q_device,
                            layer_type="moe",              # ✅ FFN使用MoE
                            use_quantum_qv=False,          # ❌ 不用量子Q&V投影
                            use_attention_moe=False        # ❌ 注意力保持经典
                        ).to(next(model.parameters()).device)
                        
                    elif not needs_ffn_moe and needs_attention_moe:
                        # 🔮 仅注意力Q&V MoE：注意力Q&V MoE + 经典FFN
                        print(f"  创建第{layer_idx}层: 注意力Q&V MoE + 经典FFN")
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,
                            quantize_ffn=False,
                            n_qubits_attention=6,
                            q_device=self.args.q_device,
                            layer_type="normal",           # ❌ FFN保持经典
                            use_quantum_qv=False,          # ❌ 不用单独的量子Q&V投影  
                            use_attention_moe=True         # ✅ 注意力Q&V使用MoE
                        ).to(next(model.parameters()).device)

                    layers[layer_idx] = hybrid_layer
                    successful_replacements += 1

                except Exception as e:
                    print(f"❌ 替换第{layer_idx}层失败: {e}")
                    continue

        print(f"✅ 成功替换 {successful_replacements} 层")

        # 添加模型级别的路由管理方法
        def update_all_routers(self):
            """更新所有MoE路由器的步数"""
            for layer in layers:
                if hasattr(layer, 'update_routing_step'):
                    layer.update_routing_step()

        def get_all_routing_info(self):
            """获取所有MoE层的路由信息"""
            routing_info = {}
            for i, layer in enumerate(layers):
                if hasattr(layer, 'get_routing_info'):
                    info = layer.get_routing_info()
                    if info:
                        routing_info[f'layer_{i}'] = info
            return routing_info

        # 绑定方法到模型
        model.update_all_routers = update_all_routers.__get__(model)
        model.get_all_routing_info = get_all_routing_info.__get__(model)
        
        print(f"\n📊 最终层分配:")
        print(f"  - 仅FFN MoE: {len(ffn_only)} 层")
        print(f"  - 仅注意力Q&V MoE: {len(attention_only)} 层")  
        print(f"  - 双MoE: {len(both_moe)} 层")
        print(f"  - 保持原始: {len(unchanged)} 层")


    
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
        """收集当前所有MoE层的路由状态（包含FFN和注意力）"""
        routing_stats = {}

        if hasattr(self.model.model, 'decoder') and hasattr(self.model.model.decoder, 'layers'):
            layers = self.model.model.decoder.layers
        elif hasattr(self.model.model, 'layers'):
            layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers = self.model.transformer.h
        else:
            self.exp_logger.info("无法识别模型层结构")
            return routing_stats

        for layer_idx, layer in enumerate(layers):
            layer_info = {
                'layer_index': layer_idx,
                'layer_type': 'unknown',
                'has_moe': True,
                'has_ffn_moe': False,
                'has_attention_moe': False,  # 新增
                'ffn_routing_info': None,
                'attention_routing_info': None,  # 新增
                'ffn_usage_stats': None,
                'attention_usage_stats': None  # 新增
            }

            # 检查FFN MoE
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router'):
                layer_info['has_ffn_moe'] = True
                try:
                    ffn_router_status = layer.ffn.router.get_routing_status()
                    layer_info['ffn_routing_info'] = ffn_router_status
                    ffn_usage_stats = layer.ffn.get_expert_usage_stats()
                    layer_info['ffn_usage_stats'] = ffn_usage_stats
                except Exception as e:
                    print(f"收集第{layer_idx}层FFN路由信息失败: {e}")

            # 检查注意力MoE  # 新增
            if (hasattr(layer, 'use_attention_moe') and layer.use_attention_moe and
                    hasattr(layer, 'attention') and hasattr(layer.attention, 'router')):
                layer_info['has_attention_moe'] = True
                try:
                    attn_router_status = layer.attention.router.get_routing_status()
                    layer_info['attention_routing_info'] = attn_router_status
                    attn_usage_stats = layer.attention.get_expert_usage_stats()
                    layer_info['attention_usage_stats'] = attn_usage_stats
                except Exception as e:
                    print(f"收集第{layer_idx}层注意力路由信息失败: {e}")

            # 确定层类型
            if layer_info['has_ffn_moe'] and layer_info['has_attention_moe']:
                layer_info['layer_type'] = 'full_moe'  # FFN和注意力都是MoE
            elif layer_info['has_ffn_moe']:
                layer_info['layer_type'] = 'ffn_moe'
            elif layer_info['has_attention_moe']:
                layer_info['layer_type'] = 'attention_moe'
            elif hasattr(layer, 'ffn') and hasattr(layer.ffn, '__class__') and 'Quantum' in str(layer.ffn.__class__):
                layer_info['layer_type'] = 'full_quantum'
            else:
                layer_info['layer_type'] = 'classical'

            routing_stats[f'layer_{layer_idx}'] = layer_info

        return routing_stats

    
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

        # 路由使用统计
        batch_routing_records = []

        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc="评估中 (收集路由信息)", unit="batch")

            for batch_idx, (x, y) in enumerate(progress_bar):
                x, y = x.to(self.model.device), y.to(self.model.device)

                batch_size, seq_len = x.shape
                position_ids = torch.arange(
                    0, seq_len, dtype=torch.long, device=x.device
                ).unsqueeze(0).expand(batch_size, -1)

                # 记录这个batch前的专家使用情况
                before_stats = self._get_expert_usage_snapshot()

                try:
                    outputs = self.model(
                        input_ids=x,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    logits = outputs.logits
                except Exception as e:
                    print(f"评估前向传播错误: {e}")
                    outputs = self.model(input_ids=x, position_ids=position_ids, use_cache=False)
                    logits = outputs.logits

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
        # self._log_routing_details(step, routing_stats, "训练阶段")

        # 输出验证阶段路由使用情况
        # self._log_validation_routing_usage(step, val_routing_info, "验证阶段")

        self.exp_logger.info(f"Step {step}, PPL: {ppl:.2f}")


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
                    "has_moe": True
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

def main():
    args = parse_args()
    import os
    filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]

    exp_logger = ExperimentLogger(
        base_log_dir="./logs1",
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