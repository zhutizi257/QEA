# roberta-base模型 适用于多种数据集
import math
import random
import sys
from typing import Optional, Union, List, Dict, Tuple
from datasets import load_dataset, DownloadConfig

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
from transformers import AutoModelForSequenceClassification

from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Subset, DataLoader

device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/models/AI-ModelScope/roberta-base"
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
        self.force_quantum_steps = 0      # 0-5000步：强制量子
        self.free_competition_start = 0   # 5000步后：自由软路由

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
    def dense_qnode(inputs, weights):
        if torch.is_complex(inputs):
            inputs = inputs.real
        if torch.is_complex(weights):
            weights = weights.real

        # 🔧 使用AngleEmbedding，它能自动处理批量数据
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))

        for layer in range(n_layers):  # 🔧 注意：这里改回从0开始
            # 密集参数化层
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i) 
                qml.RZ(weights[layer, i, 2], wires=i)
                qml.PhaseShift(weights[layer, i, 3], wires=i)
                qml.U3(weights[layer, i, 4], weights[layer, i, 5], 
                       weights[layer, i, 6], wires=i)
                qml.Rot(weights[layer, i, 7], weights[layer, i, 8], 
                        weights[layer, i, 9], wires=i)

            # 纠缠层
            if layer % 2 == 0:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            else:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return dense_qnode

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
        # weight_shapes = {"weights": (n_layers, n_qubits, 6)}
        weight_shapes = {"weights": (n_layers + 1, n_qubits, 10)}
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
            # 经典注意力处理...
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
                    attn_weights = None
                    present_key_value = None

            except Exception as e:
                print(f"经典注意力错误: {e}")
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
                # print(f"MoE处理成功，路由损失: {routing_loss.item():.6f}")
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

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        if self.layer_type == "moe":
            outputs += (routing_loss,)

        return outputs

# ★ 新增：专用于 Roberta 的混合层，把 FFN 换成 Quantum MoE
class RobertaHybridLayer(nn.Module):
    def __init__(self, original_layer, d_model, n_heads,
                 n_qubits_ffn=8, q_device="default.qubit", layer_type="moe"):
        super().__init__()

        # 注意力保持 Roberta 原版
        self.attention = original_layer.attention

        # 把 Roberta 的 FFN 组件映射成你 MoE 的经典专家接口
        #   fc1 = intermediate.dense
        #   activation_fn = intermediate.intermediate_act_fn
        #   fc2 = output.dense
        original_ffn_components = {
            'fc1': original_layer.intermediate.dense,
            'fc2': original_layer.output.dense,
            'activation_fn': original_layer.intermediate.intermediate_act_fn
        }

        # 这些在 RobertaOutput 里用于 dropout & LN
        self.output_dropout = original_layer.output.dropout
        self.output_layernorm = original_layer.output.LayerNorm

        # 你的 MoE（保持原实现）
        self.ffn = QuantumMoEFFN(
            original_ffn_components=original_ffn_components,
            d_model=d_model,
            n_qubits=n_qubits_ffn,
            q_device=q_device,
            total_training_steps=200000
        )

        # 标识给收集/日志函数用
        self.layer_type = layer_type  # "moe"
        self.d_model = d_model
        self.n_heads = n_heads

    def update_routing_step(self):
        if hasattr(self.ffn, 'router'):
            self.ffn.router.update_step()

    def get_routing_info(self):
        if hasattr(self.ffn, 'router'):
            info = self.ffn.router.get_routing_status()
            stats = self.ffn.get_expert_usage_stats()
            return {**info, **stats}
        return {}

    # ★ 关键：前向严格模仿 RobertaLayer.forward 的接口与返回格式
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False
    ):
        # 1) Self-Attention（保持原版语义，含内部残差+LayerNorm）
        attn_outputs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
        )
        attention_output = attn_outputs[0]              # 已经过 SelfOutput 的残差+LN
        attn_probs = attn_outputs[1] if output_attentions else None

        # 2) FFN：用 MoE（fc1+act+fc2 部分），然后按 RobertaOutput 做 dropout + 残差 + LayerNorm
        ffn_out, routing_loss, _, _ = self.ffn(attention_output)  # [B, S, H]
        ffn_out = self.output_dropout(ffn_out)
        layer_output = self.output_layernorm(ffn_out + attention_output)

        outputs = (layer_output,)
        if output_attentions:
            outputs = outputs + (attn_probs,)
        # 额外把 routing_loss 也返回（上层不会用，但不影响取 outputs[0]）
        outputs = outputs + (routing_loss,)
        return outputs

@dataclass
class OurArguments(TrainingArguments):
    eval_log_samples: int = 0
    offline: bool = False                     # 【新增】是否离线运行（只用缓存）
    datasets_cache_dir: Optional[str] = None
    base_log_dir: str = "./logs1"
    # 评估相关（新增）
    full_eval_steps: int = 1000            # 新增：全量评估的步频
    eval_subset_ratio: Optional[float] = 0.2  # 新增：子集比例（默认 20%）
    eval_subset_seed: Optional[int] = 42      # 子集采样随机种子（可复现）
    
    eval_max_samples: Optional[int] = None      # 上限样本数, 比如 1000
    eval_progress: bool = True                  # 是否显示评估进度条

    # ===== 新增：任务类型与数据 =====
    task_type: str = "cls"  # "lm" 或 "cls"
    task_name: Optional[str] = None  # 如: "sst2", "mrpc"...(GLUE)
    train_file: Optional[str] = None  # 自定义CSV/JSON
    validation_file: Optional[str] = None
    test_file: Optional[str] = None
    max_seq_length: int = 256
    pad_to_max_length: bool = True

    # ===== 分类任务超参 =====
    num_labels: int = 2   # 自定义数据时需要
    metric_for_best_model: str = "accuracy"  # or "f1"
    eval_strategy: str = "steps"
    eval_steps: int = 500
    logging_steps: int = 50

    # ===== 你原有的参数（保留） =====
    save_model_path: str = "./saved_quantum_model"
    save_final_model: bool = True
    save_checkpoint_steps: int = 50
    save_tokenizer: bool = True
    push_to_hub: bool = False
    hub_model_id: str = None

    use_quantum: bool = True
    quantum_ffn_layers: List[int] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    quantum_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    n_qubits: int = 8
    q_device: str = q
    freeze_classical: bool = True
    quantum_ffn_strategy: str = "full"
    train_quantum_projections: bool = True

    use_quantum_attention: bool = True
    n_qubits_attention: int = 4
    attention_quantum_layers: int = 2
    local_attention_window_size: int = 16
    local_attention_qubits: int = 4
    quantum_attention_scale: float = 0.1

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

    def make_eval_loader(self, eval_ds, collate_fn, ratio=None, max_samples=None, seed=None):
        total = len(eval_ds)
        if max_samples is not None:
            k = min(total, int(max_samples))
        else:
            r = float(ratio) if ratio is not None else 1.0
            k = max(1, int(total * r))
            k = min(k, total)

        if seed is None:
            indices = list(range(k))                     # 取前 k 条（确定）
        else:
            rng = np.random.RandomState(int(seed))       # 随机但可复现
            indices = np.sort(rng.choice(total, size=k, replace=False))

        sub_ds = Subset(eval_ds, indices)
        return DataLoader(sub_ds, batch_size=self.args.eval_batch_size, shuffle=False, collate_fn=collate_fn)

    def load_model(self):
        print("加载分词")
        tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, use_fast=False)

        print("加载模型")
        with count_time("Loading model"):
            config = AutoConfig.from_pretrained(self.args.model_name)

            # 【新增】GLUE: STS-B 是回归任务，需 num_labels=1
            task = (self.args.task_name or "").lower()
            if self.args.task_type != "cls":
                raise ValueError("roberta-base 为编码器模型，只支持 task_type='cls'。")

            if task == "stsb":
                config.num_labels = 1
                config.problem_type = "regression"  # 让 AutoModelForSequenceClassification 使用 MSELoss
            else:
                num_labels = getattr(self.args, "num_labels", 2)
                config.num_labels = num_labels

            model = AutoModelForSequenceClassification.from_pretrained(
                self.args.model_name,
                config=config,
                torch_dtype=torch.float32
            )

            device = torch.device(device111)
            model = model.to(device)
            model.train()

        if self.args.use_quantum and getattr(self.args, 'use_quantum_moe', True):
            print("开始对 Roberta 层进行量子 MoE FFN 改造...")
            self.replace_with_hybrid_quantum_moe_layers(model)

        # 【保持】冻结策略
        if self.args.use_quantum and self.args.freeze_classical:
            self.freeze_classical_parameters(model)

        return model, tokenizer

    def load_classification_data(self):
        args = self.args
        pad = "max_length" if args.pad_to_max_length else False

        # 【新增】根据参数构造 DownloadConfig
        dl_cfg = DownloadConfig(
            local_files_only=args.offline,             # 离线就只查缓存
            cache_dir=args.datasets_cache_dir          # 可选：自定义缓存目录
        )

        if args.task_name is not None:
            # 【修改】把 download_config 传进去
            ds = load_dataset("glue", args.task_name, download_config=dl_cfg)
            label_feat = ds["train"].features.get("label", None)
            if label_feat is not None and hasattr(label_feat, "names"):
                label_names = label_feat.names
                num_labels = len(label_names)
                self.model.config.num_labels = num_labels

            def preprocess(examples):
                task_to_keys = {
                    "cola": ("sentence", None),
                    "mnli": ("premise", "hypothesis"),
                    "mrpc": ("sentence1", "sentence2"),
                    "qnli": ("question", "sentence"),
                    "qqp": ("question1", "question2"),
                    "rte": ("sentence1", "sentence2"),
                    "sst2": ("sentence", None),
                    "stsb": ("sentence1", "sentence2"),
                    "wnli": ("sentence1", "sentence2"),
                }
                s1, s2 = task_to_keys[args.task_name]
                texts = (examples[s1],) if s2 is None else (examples[s1], examples[s2])
                enc = self.tokenizer(*texts, max_length=args.max_seq_length,
                                    truncation=True, padding=pad)
                return enc

            ds = ds.map(preprocess, batched=True)

            if args.task_name == "mnli":
                train_ds = ds["train"]
                eval_ds  = ds["validation_matched"]
                test_ds  = ds.get("test_matched", None)
            else:
                train_ds = ds["train"]
                eval_ds  = ds["validation"]
                test_ds  = ds.get("test", None)

            return train_ds, eval_ds, test_ds

        # 【修改】自定义数据也传入 download_config
        data_files = {}
        if args.train_file:      data_files["train"] = args.train_file
        if args.validation_file: data_files["validation"] = args.validation_file
        if args.test_file:       data_files["test"] = args.test_file

        ext = (args.train_file or args.validation_file or args.test_file).split(".")[-1]
        assert ext in ("csv", "json"), "Only csv/json supported"

        ds = load_dataset(ext, data_files=data_files, download_config=dl_cfg)  # 【修改】

        cols = ds["train"].column_names
        has_pair = all(k in cols for k in ("sentence1", "sentence2"))
        text_keys = ("sentence1", "sentence2") if has_pair else ("text", None)

        if "label" not in cols:
            raise ValueError("自定义数据需要包含 label 列")

        def preprocess(examples):
            s1 = text_keys[0]
            s2 = text_keys[1]
            texts = (examples[s1],) if s2 is None else (examples[s1], examples[s2])
            enc = self.tokenizer(*texts, max_length=args.max_seq_length,
                                truncation=True, padding=pad)
            return enc

        ds = ds.map(preprocess, batched=True)
        train_ds = ds.get("train", None)
        eval_ds  = ds.get("validation", None)
        test_ds  = ds.get("test", None)
        return train_ds, eval_ds, test_ds
    def train_text_classification(self, train_ds, eval_ds):
        # DataLoader
        def collate_fn(features):
            # 简单版本：把标签抽出来，其余交给 tokenizer 的 pad
            labels = [f["label"] for f in features]
            batch = self.tokenizer.pad(
                {k: [f[k] for f in features] for k in features[0] if k in ["input_ids", "attention_mask", "token_type_ids"]},
                padding="longest",
                return_tensors="pt",
            )
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
            return batch
        self.exp_logger.info(f"训练集样本数 = {len(train_ds)}")
        self.exp_logger.info(f"验证集样本数 = {len(eval_ds)}")

        train_loader = DataLoader(train_ds, batch_size=self.args.train_batch_size, shuffle=True, collate_fn=collate_fn)
        # 全量
        eval_loader_full = DataLoader(eval_ds, batch_size=self.args.eval_batch_size, shuffle=False, collate_fn=collate_fn)

        # 20% 子集（固定种子/或按需换一批）
        eval_loader_subset = self.make_eval_loader(
            eval_ds, collate_fn, ratio=self.args.eval_subset_ratio or 0.2,
            max_samples=self.args.eval_max_samples, seed=self.args.eval_subset_seed
        )

        # Optim
        if self.args.use_quantum and self.args.freeze_classical:
            self.freeze_classical_parameters(self.model)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=max(10, int(0.02*self.args.max_steps)), num_training_steps=self.args.max_steps
        )

        self.exp_logger.info(f"可训练参数总数: {sum(p.numel() for p in trainable_params):,}")

        step = 0
        pbar = tqdm(total=self.args.max_steps, desc="Training (Quantum MoE - Classification)")
        recent_losses, recent_routing_losses = [], []

        self.model.train()
        while step < self.args.max_steps:
            for batch in train_loader:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                optimizer.zero_grad()

                # Forward（AutoModelForSequenceClassification 会内部计算 loss）
                outputs = self.model(**batch)
                main_loss = outputs.loss

                # 叠加路由损失
                routing_loss, moe_layer_count = self._collect_routing_loss_from_layers()
                total_loss = main_loss + self.args.moe_routing_loss_weight * routing_loss

                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"异常损失: {total_loss.item()}")
                    continue

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()

                self._safe_update_routers()

                recent_losses.append(main_loss.item())
                recent_routing_losses.append(float(routing_loss.item()) if torch.is_tensor(routing_loss) else float(routing_loss))
                if len(recent_losses) > 100:
                    recent_losses.pop(0); recent_routing_losses.pop(0)

                step += 1
                avg_loss = sum(recent_losses)/len(recent_losses)
                avg_routing = sum(recent_routing_losses)/len(recent_routing_losses) if recent_routing_losses else 0.0

                # 【修改】原来这里直接 set_postfix(...)；现在先拼一个 dict，后面再补“Q%”并一次性 set_postfix
                postfix = {
                    'Loss': f'{main_loss.item():.4f}',
                    'AvgLoss': f'{avg_loss:.4f}',
                    'Route': f'{avg_routing:.4f}',
                    'MoE': f'{moe_layer_count}',
                    'Step': f'{step}/{self.args.max_steps}'
                }

                # 【新增】简要量子比例摘要（所有 MoE 层 quantum_ratio 的平均值），显示成 Q%
                try:
                    stats = self._collect_routing_stats()  # 已实现：返回每层 has_moe / usage_stats(含 quantum_ratio)
                    total_q_ratio = 0.0
                    cnt = 0
                    for _, info in stats.items():
                        if info.get('has_moe', False) and info.get('usage_stats'):
                            q_ratio = info['usage_stats'].get('quantum_ratio', None)
                            # 仅在统计值有效时计入
                            if q_ratio is not None and isinstance(q_ratio, (int, float)):
                                total_q_ratio += float(q_ratio)
                                cnt += 1
                    if cnt > 0:
                        avg_q_ratio = total_q_ratio / cnt
                        postfix['Q%'] = f'{avg_q_ratio:.1%}'   # 例如 62.3%
                except Exception:
                    # 不让统计失败影响训练显示
                    pass

                # 【修改】统一在这里更新 tqdm 后缀
                pbar.set_postfix(postfix)
                pbar.update(1)

                # 评估（全量 / 子集）
                if step > 0 and (step % self.args.full_eval_steps == 0):
                    m = self.evaluate_text_classification(eval_loader_full)        # 全量验证
                    self.exp_logger.info(f"[Eval-FULL] step={step} acc={m.get('accuracy', 0):.4f} f1={m.get('f1', 0):.4f} "
                                        f"pearson={m.get('pearson', 0):.4f} spearman={m.get('spearman', 0):.4f} mcc={m.get('mcc', 0):.4f}")
                    self.model.train()

                elif step > 0 and (step % self.args.eval_steps == 0):
                    m = self.evaluate_text_classification(eval_loader_subset)      # 子集验证
                    self.exp_logger.info(f"[Eval-20%] step={step} acc={m.get('accuracy', 0):.4f} f1={m.get('f1', 0):.4f} "
                                        f"pearson={m.get('pearson', 0):.4f} spearman={m.get('spearman', 0):.4f} mcc={m.get('mcc', 0):.4f}")
                    self.model.train()

                if step >= self.args.max_steps:
                    break

        pbar.close()
        self.exp_logger.info("文本分类训练完成!")

    # 【新增】任务指标打印辅助
    def _log_task_metric(self, step, metrics: dict, tag: str = ""):
        task = (self.args.task_name or "").lower()
        if task in ["sst2", "qnli", "rte", "mnli"]:
            msg = f"[Eval-{tag}] step={step} acc={metrics['accuracy']:.4f}"
        elif task in ["mrpc", "qqp"]:
            msg = f"[Eval-{tag}] step={step} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}"
        elif task == "cola":
            msg = f"[Eval-{tag}] step={step} mcc={metrics['matthews_correlation']:.4f}"
        elif task == "stsb":
            msg = f"[Eval-{tag}] step={step} pearson={metrics['pearson']:.4f} spearman={metrics['spearman']:.4f}"
        else:
            msg = f"[Eval-{tag}] step={step} {metrics}"
        self.exp_logger.info(msg)

    # def evaluate_text_classification(self, eval_loader, desc="Evaluating"):
    #     self.model.eval()
    #     preds, labels = [], []

    #     # 【新增】要打印的样例条数（0 表示不打印）
    #     log_k = int(getattr(self.args, "eval_log_samples", 0) or 0)
    #     sample_logs = []  # 【新增】保存若干条样例
    #     id2label = getattr(self.model.config, "id2label", None)  # 【新增】映射到可读标签
    #     task = (self.args.task_name or "").lower()

    #     iterator = eval_loader
    #     if self.args.eval_progress:
    #         try:
    #             total_batches = len(eval_loader)
    #         except TypeError:
    #             total_batches = None
    #         iterator = tqdm(eval_loader, total=total_batches, desc=desc, unit="batch")

    #     with torch.no_grad():
    #         for batch in iterator:
    #             labels.extend(batch["labels"].tolist())
    #             batch_on_dev = {k: v.to(self.model.device) for k, v in batch.items()}
    #             outputs = self.model(**batch_on_dev)
    #             logits = outputs.logits

    #             # —— 收集预测
    #             if task == "stsb":
    #                 # 回归：直接取实数
    #                 batch_pred = logits.squeeze(-1).detach().cpu().tolist()
    #                 if isinstance(batch_pred, (int, float)):
    #                     batch_pred = [float(batch_pred)]
    #                 preds.extend([float(x) for x in batch_pred])
    #             else:
    #                 batch_pred = logits.argmax(dim=-1).detach().cpu().tolist()
    #                 preds.extend(batch_pred)

    #             # 【新增】采样打印：仅收集前 log_k 条
    #             if log_k > 0 and len(sample_logs) < log_k:
    #                 # 还需要多少条
    #                 remain = log_k - len(sample_logs)
    #                 n = min(remain, logits.size(0))

    #                 # 解码文本做可读展示（尽量不引入额外字段）
    #                 # 注意：这只是把 input_ids 还原成人类可读文本，并不完美等同于原始句对显示
    #                 try:
    #                     decoded = self.tokenizer.batch_decode(
    #                         batch["input_ids"][:n].detach().cpu().tolist(),
    #                         skip_special_tokens=True,  # 只保留人类可读内容
    #                     )
    #                 except Exception:
    #                     decoded = ["<decode_failed>"] * n

    #                 if task == "stsb":
    #                     # 回归：仅打印分数
    #                     for i in range(n):
    #                         y = float(batch["labels"][i].item())
    #                         yhat = float(logits[i].squeeze(-1).detach().cpu().item())
    #                         sample_logs.append({
    #                             "text": decoded[i],
    #                             "label": f"{y:.3f}",
    #                             "pred": f"{yhat:.3f}",
    #                             "extra": ""
    #                         })
    #                 else:
    #                     # 分类：打印预测标签 + 置信度
    #                     probs = torch.softmax(logits[:n], dim=-1).detach().cpu().tolist()
    #                     for i in range(n):
    #                         yi = int(batch["labels"][i].item())
    #                         yhat_i = int(torch.tensor(batch_pred[i]).item()) if i < len(batch_pred) else None

    #                         # 可读标签名
    #                         if id2label and isinstance(id2label, dict):
    #                             y_name = id2label.get(yi, str(yi))
    #                             yhat_name = id2label.get(yhat_i, str(yhat_i))
    #                         else:
    #                             y_name, yhat_name = str(yi), str(yhat_i)

    #                         # 置信度
    #                         conf = None
    #                         if yhat_i is not None and yhat_i < len(probs[i]):
    #                             try:
    #                                 conf = float(probs[i][yhat_i])
    #                             except Exception:
    #                                 conf = None

    #                         extra = f"conf={conf:.3f}" if conf is not None else ""
    #                         sample_logs.append({
    #                             "text": decoded[i],
    #                             "label": y_name,
    #                             "pred": yhat_name,
    #                             "extra": extra
    #                         })

    #     # ---- 任务特定指标（与你现有逻辑一致） ----
    #     metrics = {}
    #     from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
    #     import numpy as np

    #     if task in {"sst2", "qnli", "rte", "mnli", "wnli"}:
    #         metrics["accuracy"] = accuracy_score(labels, preds)

    #     elif task in {"mrpc", "qqp"}:
    #         metrics["accuracy"] = accuracy_score(labels, preds)
    #         try:
    #             metrics["f1"] = f1_score(labels, preds)
    #         except Exception:
    #             metrics["f1"] = 0.0

    #     elif task == "cola":
    #         try:
    #             metrics["mcc"] = matthews_corrcoef(labels, preds)
    #         except Exception:
    #             metrics["mcc"] = 0.0

    #     elif task == "stsb":
    #         y_true = np.array(labels, dtype=float)
    #         y_pred = np.array(preds, dtype=float)
    #         try:
    #             pear = float(np.corrcoef(y_true, y_pred)[0, 1])
    #         except Exception:
    #             pear = 0.0
    #         try:
    #             from scipy.stats import spearmanr
    #             spear = float(spearmanr(y_true, y_pred).correlation)
    #         except Exception:
    #             spear = 0.0
    #         metrics["pearson"] = pear
    #         metrics["spearman"] = spear

    #     else:
    #         try:
    #             metrics["accuracy"] = accuracy_score(labels, preds)
    #             metrics["f1"] = f1_score(labels, preds, average="weighted")
    #         except Exception:
    #             metrics["accuracy"] = 0.0
    #             metrics["f1"] = 0.0

    #     self.exp_logger.info(f"[Eval] {desc} 样本数={len(labels)}  指标={metrics}")

    #     # 【新增】把样例逐行写入日志
    #     if log_k > 0 and sample_logs:
    #         self.exp_logger.info(f"[Eval] 样例对齐 (前 {len(sample_logs)} 条)：")
    #         for j, row in enumerate(sample_logs, 1):
    #             # 单行简洁摘要：#idx | pred vs gold | conf | text
    #             if row["extra"]:
    #                 self.exp_logger.info(f"#{j:02d} pred={row['pred']} vs gold={row['label']}  {row['extra']}  |  {row['text']}")
    #             else:
    #                 self.exp_logger.info(f"#{j:02d} pred={row['pred']} vs gold={row['label']}  |  {row['text']}")

    #     return metrics
    
    def evaluate_text_classification(self, eval_loader, desc="Evaluating"):
        """【修改】根据 GLUE 任务自动计算相应指标：
        - MNLI/QNLI/SST-2/RTE: accuracy
        - MRPC/QQP: accuracy + F1
        - CoLA: Matthews corr.
        - STS-B: Pearson + Spearman（回归）
        """
        from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
        import numpy as np

        task = (self.args.task_name or "").lower()
        self.model.eval()
        preds, labels = [], []

        iterator = eval_loader
        if self.args.eval_progress:
            try:
                total_batches = len(eval_loader)
            except TypeError:
                total_batches = None
            iterator = tqdm(eval_loader, total=total_batches, desc=desc, unit="batch")

        with torch.no_grad():
            for batch in iterator:
                labels.extend(batch["labels"].tolist())
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                logits = self.model(**batch).logits

                # 【修改】STS-B 走回归输出，其余走分类 argmax
                if task == "stsb":
                    preds.extend(logits.squeeze(-1).detach().cpu().tolist())
                else:
                    preds.extend(logits.argmax(dim=-1).detach().cpu().tolist())

        # ===== 指标计算 =====
        metrics = {}
        if task in ["sst2", "qnli", "rte", "mnli"]:
            metrics["accuracy"] = accuracy_score(labels, preds)

        elif task in ["mrpc", "qqp"]:
            metrics["accuracy"] = accuracy_score(labels, preds)
            # 【修改】二分类 F1（QQP/MRPC 的正类是 1）
            try:
                metrics["f1"] = f1_score(labels, preds)
            except Exception:
                metrics["f1"] = 0.0

        elif task == "cola":
            metrics["matthews_correlation"] = matthews_corrcoef(labels, preds)

        elif task == "stsb":
            # 将标签转为 float 以确保相关系数正确
            y_true = np.array(labels, dtype=float)
            y_pred = np.array(preds, dtype=float)
            # 皮尔逊 / 斯皮尔曼
            try:
                from scipy.stats import pearsonr, spearmanr
                metrics["pearson"] = pearsonr(y_true, y_pred)[0]
                metrics["spearman"] = spearmanr(y_true, y_pred).correlation
            except Exception:
                # 没有 scipy 时的简单回退（仅 Pearson）
                y_true_c = (y_true - y_true.mean()) / (y_true.std() + 1e-12)
                y_pred_c = (y_pred - y_pred.mean()) / (y_pred.std() + 1e-12)
                metrics["pearson"] = float((y_true_c * y_pred_c).mean())
                metrics["spearman"] = float("nan")

        else:
            # 默认：accuracy + weighted F1
            metrics["accuracy"] = accuracy_score(labels, preds)
            try:
                metrics["f1"] = f1_score(labels, preds, average="weighted")
            except Exception:
                metrics["f1"] = 0.0

        self.exp_logger.info(f"[Eval] {desc} 样本数={len(labels)}")
        return metrics


    def _collect_routing_loss_from_layers(self):
        """从 RobertaHybridLayer 收集路由损失"""
        routing_loss = torch.tensor(0.0, device=next(self.model.parameters()).device, requires_grad=True)
        moe_layer_count = 0

        # ★ 修改：Roberta 的层路径
        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            print("❌ 未找到 Roberta 层结构")
            return routing_loss, 0

        layers = self.model.roberta.encoder.layer

        for layer_idx, layer in enumerate(layers):
            if hasattr(layer, 'layer_type') and layer.layer_type == "moe" and hasattr(layer, 'ffn'):
                moe_layer_count += 1
                try:
                    if hasattr(layer.ffn, 'last_routing_loss'):
                        layer_routing_loss = layer.ffn.last_routing_loss
                    elif hasattr(layer.ffn, 'get_routing_loss'):
                        layer_routing_loss = layer.ffn.get_routing_loss()
                    else:
                        layer_routing_loss = torch.tensor(0.0, device=routing_loss.device)

                    routing_loss = routing_loss + layer_routing_loss

                    if moe_layer_count == 1:
                        print(f"层{layer_idx}路由损失: {float(layer_routing_loss):.6f}")

                except Exception as e:
                    print(f"获取层{layer_idx}路由损失失败: {e}")

        if moe_layer_count > 0:
            routing_loss = routing_loss / moe_layer_count
        else:
            print("警告：没有找到任何 MoE 层!")

        return routing_loss, moe_layer_count

    def _safe_update_routers(self):
        """安全地更新 Roberta 所有 MoE 层的路由器步数"""
        try:
            if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
                return
            layers = self.model.roberta.encoder.layer

            for layer in layers:
                if hasattr(layer, 'layer_type') and layer.layer_type == "moe" and hasattr(layer, 'ffn') \
                and hasattr(layer.ffn, 'router') and hasattr(layer.ffn.router, 'update_step'):
                    layer.ffn.router.update_step()
        except Exception as e:
            print(f"更新路由器错误: {e}")

    def freeze_classical_parameters(self, model):
        quantum_param_count = 0
        classical_param_count = 0
        frozen_count = 0
        trainable_count = 0

        # ★ 修改：把 classifier 也作为可训练（否则分类头学不动）
        # trainable_keywords = [
        #     'quantum_expert',
        #     'router',
        #     'classifier'      # ★ 修改
        # ]

        trainable_keywords = [
            'quantum_expert',
            'router',
            'classifier',
            'layernorm',        # LayerNorm参数
            'LayerNorm',        # 不同命名的LayerNorm
            'gate_proj',        # 经典专家的gate投影
            'scale'             # 缩放参数
        ]

        # 其余全部默认冻结（不用枚举）
        for name, param in model.named_parameters():
            is_trainable = any(k in name for k in trainable_keywords)
            param.requires_grad = is_trainable

            if is_trainable:
                trainable_count += 1
                quantum_param_count += param.numel()
            else:
                frozen_count += 1
                classical_param_count += param.numel()

        print(f"🔒 精确参数冻结完成:")
        print(f"  - 可训练参数数量: {trainable_count}")
        print(f"  - 冻结参数数量: {frozen_count}")
        print(f"  - 可训练参数总量: {quantum_param_count:,}")
        print(f"  - 冻结参数总量: {classical_param_count:,}")

        print("\n📋 可训练参数示例（前20条）:")
        shown = 0
        for name, p in model.named_parameters():
            if p.requires_grad:
                print(f"  ✅ {name}")
                shown += 1
                if shown >= 20:
                    break

        return quantum_param_count, classical_param_count

    def replace_with_hybrid_quantum_moe_layers(self, model):
        print("🔧 replace_with_hybrid_quantum_moe_layers (Roberta) 被调用!")

        # ★ 修改：仅支持 Roberta
        assert hasattr(model, 'roberta') and hasattr(model.roberta, 'encoder') \
            and hasattr(model.roberta.encoder, 'layer'), "当前替换函数仅支持 Roberta 结构"

        d_model = model.config.hidden_size
        n_heads = model.config.num_attention_heads
        layers = model.roberta.encoder.layer
        total_layers = len(layers)

        # ★ 修改：这里默认把所有层都换成 MoE-FFN（你也可加白名单）
        moe_layers = list(range(total_layers))
        print(f"  - Roberta 层数: {total_layers}")
        print(f"  - 量子 MoE FFN 层: {moe_layers}")

        replaced = 0
        device = next(model.parameters()).device

        for idx in moe_layers:
            orig = layers[idx]
            try:
                new_layer = RobertaHybridLayer(
                    original_layer=orig,
                    d_model=d_model,
                    n_heads=n_heads,
                    n_qubits_ffn=self.args.n_qubits,
                    q_device=self.args.q_device,
                    layer_type="moe"
                ).to(device)
                layers[idx] = new_layer
                replaced += 1
            except Exception as e:
                print(f"❌ 第{idx}层替换失败：{e}")

        print(f"✅ 成功替换 {replaced}/{total_layers} 层为 RobertaHybridLayer")

    def debug_model_layers_detailed(self):
        print("\n" + "=" * 80)
        print("🔍 详细模型层调试 (Roberta)")
        print("=" * 80)

        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            print("❌ 未找到 Roberta 层结构")
            return None

        layers = self.model.roberta.encoder.layer
        print(f"✅ 找到 layers: model.roberta.encoder.layer, 层数: {len(layers)}")

        moe_layers = []
        for i, layer in enumerate(layers):
            print(f"\n第{i}层: {type(layer).__name__}")
            if hasattr(layer, 'attention'):
                print(f"  ✅ attention: {type(layer.attention).__name__}")
            if hasattr(layer, 'ffn'):
                print(f"  ✅ ffn: {type(layer.ffn).__name__}")
            if hasattr(layer, 'layer_type'):
                print(f"  ✅ layer_type: {layer.layer_type}")
                if getattr(layer, 'layer_type') == "moe":
                    moe_layers.append(i)

        print(f"\n📊 总结: MoE层 {moe_layers}")
        return {'layers': layers, 'moe_layers': moe_layers, 'total_layers': len(layers)}

    def _collect_routing_stats(self):
        stats = {}
        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            self.exp_logger.info("无法识别 Roberta 层结构")
            return stats

        layers = self.model.roberta.encoder.layer
        for idx, layer in enumerate(layers):
            info = {'layer_index': idx, 'layer_type': 'classical', 'has_moe': False, 'routing_info': None, 'usage_stats': None}
            if hasattr(layer, 'layer_type') and layer.layer_type == "moe" and hasattr(layer, 'ffn'):
                info['layer_type'] = 'quantum_moe'; info['has_moe'] = True
                try:
                    info['routing_info'] = layer.get_routing_info() if hasattr(layer, 'get_routing_info') else None
                    info['usage_stats'] = layer.ffn.get_expert_usage_stats()
                except Exception as e:
                    print(f"收集第{idx}层路由信息失败: {e}")
            stats[f'layer_{idx}'] = info
        return stats

    def _get_expert_usage_snapshot(self):
        snap = {}
        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            return snap
        layers = self.model.roberta.encoder.layer
        for idx, layer in enumerate(layers):
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'get_expert_usage_stats'):
                s = layer.ffn.get_expert_usage_stats()
                snap[f'layer_{idx}'] = {'layer_index': idx,
                                        'classical_usage': s.get('classical_usage', 0),
                                        'quantum_usage': s.get('quantum_usage', 0)}
        return snap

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
        base_log_dir=args.base_log_dir,
        experiment_name="",
        filename_without_ext=filename_without_ext
    )
    exp_logger.save_config(args)

    os.makedirs("result", exist_ok=True)
    set_seed(args.seed)

    framework = Framework(args, task=None, exp_logger=exp_logger)

    print("🔍 开始调试模型结构...")
    _ = framework.debug_model_layers_detailed()

    if args.task_type == "cls":
        # ===== 文本分类 =====
        train_ds, eval_ds, test_ds = framework.load_classification_data()
        logger.info("开始分类训练")
        framework.train_text_classification(train_ds, eval_ds)
        metrics = framework.evaluate_text_classification(
            DataLoader(eval_ds, batch_size=args.eval_batch_size, shuffle=False,
                       collate_fn=lambda feats: framework.tokenizer.pad(
                           {k: [f[k] for f in feats if k in f and k in ["input_ids","attention_mask","token_type_ids"]]
                            for k in ["input_ids","attention_mask","token_type_ids"] if k in feats[0]},
                           padding="longest", return_tensors="pt"
                       ) | {"labels": torch.tensor([f["label"] for f in feats], dtype=torch.long)}
            )
        )
        logger.info(f"Final Eval: acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}")

        results = {
            'accuracy': metrics['accuracy'],
            'f1': metrics['f1'],
        }

        # 参数统计
        total_params = sum(p.numel() for p in framework.model.parameters())
        trainable_params = sum(p.numel() for p in framework.model.parameters() if p.requires_grad)
        results.update({
            '全部参数': total_params,
            '可训练参数': trainable_params,
            '比例(%)': trainable_params / total_params * 100
        })
        exp_logger.finalize(results)
        for k, v in results.items():
            logger.info(f"{k}: {v}")

        # 可选：保存（依旧复用你的保存逻辑）
        if args.save_final_model:
            framework.save_quantum_model(args.save_model_path, framework.tokenizer, save_config=True)


if __name__ == "__main__":
    main()