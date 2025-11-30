"""
第一版纯粹的 Qora 模型
"""
import copy
import math
import random
import sys
import time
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
name = "/home/zhangchenhao/project/pretrained_model/Llama-7b"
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

        # 🆕 新的三阶段策略
        # self.force_classical_steps = 10000  # 0-1万步：强制经典
        self.force_quantum_steps = 10000  # 1万-2万步：强制量子
        self.free_competition_start = 10000  # 2万步后：自由竞争

        # 自由竞争阶段的过渡参数
        self.soft_temperature = 5.0
        self.hard_temperature = 0.01

    def get_current_phase_and_temperature(self):
        # 安全获取step值
        if isinstance(self.training_step, torch.Tensor):
            step = self.training_step.item()
        else:
            step = int(self.training_step)

        if step < self.force_classical_steps:
            # 阶段1: 强制经典 (0-1万步)
            phase = "force_classical"
            temperature = self.hard_temperature
            use_hard = True

        elif step < self.force_classical_steps + self.force_quantum_steps:
            # 阶段2: 强制量子 (1万-2万步)
            phase = "force_quantum"
            temperature = self.hard_temperature
            use_hard = True

        else:
            # 阶段3: 自由竞争 (2万步后)
            remaining_steps = step - self.free_competition_start
            competition_total_steps = max(1, self.total_training_steps - self.free_competition_start)

            # 自由竞争阶段内部的soft->hard过渡
            pure_soft_ratio = 0.1  # 前10%纯软路由
            transition_ratio = 0.1  # 接下来10%过渡期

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

        phase, temperature, use_hard = self.get_current_phase_and_temperature()

        # 计算当前阶段的进度
        if step < self.force_classical_steps:
            progress = step / self.force_classical_steps
            stage_info = f"强制经典阶段 ({step}/{self.force_classical_steps})"
        elif step < self.force_classical_steps + self.force_quantum_steps:
            quantum_step = step - self.force_classical_steps
            progress = quantum_step / self.force_quantum_steps
            stage_info = f"强制量子阶段 ({quantum_step}/{self.force_quantum_steps})"
        else:
            free_step = step - self.free_competition_start
            progress = min(1.0, free_step / max(1, self.total_training_steps - self.free_competition_start))
            stage_info = f"自由竞争阶段 ({free_step}步)"

        return {
            'step': step,
            'phase': phase,
            'stage_info': stage_info,
            'temperature': temperature,
            'progress': progress,
            'use_hard_routing': use_hard
        }

    def calculate_enhanced_routing_loss(self, routing_weights, logits, phase=None):
        """计算路由损失（强制阶段时减少损失权重）"""
        losses = []

        # 在强制阶段，路由损失权重应该很小，因为我们不希望改变强制的路由决策
        if phase in ["force_classical", "force_quantum"]:
            loss_weight = 0.001  # 很小的权重
        else:
            loss_weight = 0.01  # 正常权重

        # 专家使用率
        expert_usage = routing_weights.mean(dim=[0, 1])  # [2]

        # 1. 负载均衡损失
        balance_loss = torch.var(expert_usage)
        losses.append(balance_loss * loss_weight)

        # 2. 熵损失
        routing_probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(routing_probs * torch.log(routing_probs + 1e-8), dim=-1)
        entropy_loss = entropy.mean()
        losses.append(entropy_loss * loss_weight * 0.1)

        total_loss = sum(losses)
        return total_loss

    def forward(self, x, force_evaluation_mode=False):
        logits = self.gate(x)  # [batch, seq, 2]
        phase, temperature, should_use_hard = self.get_current_phase_and_temperature()

        # 获取当前步数
        current_step = self.training_step.item() if isinstance(self.training_step, torch.Tensor) else int(
            self.training_step)

        batch_size, seq_len, _ = x.shape

        # 🆕 根据阶段决定路由策略
        if phase == "force_classical":
            # 强制使用经典专家
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 0] = 1.0  # 全部给经典专家
            phase_info = f"forced_classical"

        elif phase == "force_quantum":
            # 强制使用量子专家
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device)
            routing_weights[:, :, 1] = 1.0  # 全部给量子专家
            phase_info = f"forced_quantum"

        else:
            # 自由竞争阶段 - 使用原来的soft->hard逻辑
            if should_use_hard:
                # 硬路由模式
                routing_weights = F.one_hot(torch.argmax(logits, dim=-1), num_classes=2).float()
                phase_info = f"free_{phase.replace('free_', '')}_hard"
            else:
                # 软路由模式
                routing_weights = F.softmax(logits / temperature, dim=-1)
                phase_info = f"free_{phase.replace('free_', '')}_soft"

        # 计算路由损失
        routing_loss = self.calculate_enhanced_routing_loss(routing_weights, logits, phase)

        return routing_weights, routing_loss, phase_info, temperature

    def get_detailed_routing_stats(self, x):
        with torch.no_grad():
            logits = self.gate(x)
            phase, temperature, should_use_hard = self.get_current_phase_and_temperature()
            current_step = self.training_step.item() if isinstance(self.training_step, torch.Tensor) else int(
                self.training_step)

            # 计算自然的软路由权重（无论当前使用什么模式）
            soft_weights = F.softmax(logits / temperature, dim=-1)
            expert_usage = soft_weights.mean(dim=[0, 1])

            # 当前阶段信息
            if phase == "force_classical":
                current_strategy = "强制经典专家"
                expected_usage = [1.0, 0.0]
            elif phase == "force_quantum":
                current_strategy = "强制量子专家"
                expected_usage = [0.0, 1.0]
            else:
                current_strategy = "自由竞争"
                expected_usage = expert_usage.cpu().numpy()

            return {
                'step': current_step,
                'phase': phase,
                'strategy': current_strategy,
                'temperature': temperature,
                'natural_expert_preference': expert_usage.cpu().numpy(),  # 模型自然倾向
                'actual_expert_usage': expected_usage,  # 实际使用
                'logits_stats': {
                    'mean': logits.mean().item(),
                    'std': logits.std().item(),
                    'min': logits.min().item(),
                    'max': logits.max().item()
                }
            }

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

        if phase == "hard" or (phase == "transition" and routing_weights.max(dim=-1)[0].mean() > 0.8):
            expert_choice = torch.argmax(routing_weights, dim=-1)
            classical_mask = (expert_choice == 0).unsqueeze(-1).float()
            quantum_mask = (expert_choice == 1).unsqueeze(-1).float()

            combined_output = (classical_output * classical_mask +
                               quantum_output * quantum_mask)

            # 🔧 修复这里：确保类型正确
            classical_count = classical_mask.sum().long()
            quantum_count = quantum_mask.sum().long()

            self.classical_usage_count = self.classical_usage_count + classical_count
            self.quantum_usage_count = self.quantum_usage_count + quantum_count

        else:
            classical_weight = routing_weights[:, :, 0:1]
            quantum_weight = routing_weights[:, :, 1:2]

            combined_output = (classical_output * classical_weight +
                               quantum_output * quantum_weight)

            # 🔧 软路由模式也要统计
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
        flat = x_proj.view(-1, x_proj.size(-1))  # torch.Size([256, 8])

        q_out = self.quantum_layer(flat)

        if torch.is_complex(q_out):
            q_out = q_out.real

        out = self.proj_out(q_out)

        out = residual_flat + self.scale * out

        return out.view(*orig_shape, self.d_model)

class QuantumTransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, q_device="default.qubit", n_qubits_attention=8, n_qubits_ffn=8):
        super().__init__()

        self.quantum_attention = SequenceLevelQuantumAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_qubits=n_qubits_attention,
            # seq_len=128  # 添加序列长度参数
        )

        self.quantum_ffn = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits_ffn,
            q_device=q_device
        )

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

        self.attn_scale = nn.Parameter(torch.tensor(0.1))
        self.ffn_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden_states, attention_mask=None, **kwargs):

        residual = hidden_states
        normalized = self.layer_norm1(hidden_states)

        try:
            attn_output = self.quantum_attention(normalized, attention_mask)
            hidden_states = residual + self.attn_scale * attn_output

        except Exception as e:
            print(f"量子注意力层错误: {e}")
            hidden_states = residual  # 如果出错，跳过这一层

        # 量子FFN块
        residual = hidden_states
        normalized = self.layer_norm2(hidden_states)

        try:
            # print("进入量子ffn")
            ffn_output = self.quantum_ffn(normalized)
            hidden_states = residual + self.ffn_scale * ffn_output
            # print("出了量子ffn")
        except Exception as e:
            print(f"量子FFN层错误: {e}")
            hidden_states = residual  # 如果出错，跳过这一层

        return hidden_states

class SequenceLevelQuantumAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_qubits=8, seq_len=128):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_qubits = n_qubits
        self.seq_len = seq_len

        self.seq_proj = nn.Linear(d_model * seq_len, n_qubits)
        self.seq_out_proj = nn.Linear(n_qubits, d_model * seq_len)

        self.sequence_quantum_circuit = self._create_sequence_circuit()

        self.scale = nn.Parameter(torch.tensor(0.05))
        self.layer_norm = nn.LayerNorm(d_model)

    def _create_sequence_circuit(self):
        dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def sequence_quantum_node(inputs, weights):
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real

            qml.templates.AngleEmbedding(inputs[:self.n_qubits], wires=range(self.n_qubits))

            for layer in range(2):
                for i in range(self.n_qubits):
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)

                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        weight_shapes = {"weights": (2, self.n_qubits, 3)}
        return qml.qnn.TorchLayer(sequence_quantum_node, weight_shapes)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, d_model = x.shape
        residual = x

        outputs = []

        for b in range(batch_size):
            seq_flat = x[b].flatten()
            seq_quantum_input = self.seq_proj(seq_flat)

            try:
                seq_quantum_out = self.sequence_quantum_circuit(seq_quantum_input)

                if torch.is_complex(seq_quantum_out):
                    seq_quantum_out = seq_quantum_out.real
            except Exception as e:
                seq_quantum_out = torch.zeros(self.n_qubits, device=x.device)

            seq_output = self.seq_out_proj(seq_quantum_out)
            seq_output = seq_output.view(seq_len, d_model)
            outputs.append(seq_output)

        quantum_output = torch.stack(outputs)
        return self.layer_norm(residual + self.scale * quantum_output)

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

class HellaSwagEvaluator:
    """HellaSwag评估器 - 集成到训练过程中，包含详细结果记录"""

    def __init__(self, model, tokenizer, device, max_samples=100):
        """
        初始化HellaSwag评估器
        Args:
            model: 训练中的模型
            tokenizer: 分词器
            device: 设备
            max_samples: 每次评估的最大样本数（为了节省时间）
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_samples = max_samples
        self.hellaswag_dataset = None
        self.evaluation_history = []
        self.detailed_results = []  # 🆕 存储详细结果

        # 尝试加载HellaSwag数据集
        self._load_hellaswag_dataset()

    def _load_hellaswag_dataset(self):
        """加载HellaSwag验证数据集"""
        try:
            print("🔄 加载HellaSwag数据集...")
            self.hellaswag_dataset = load_dataset("hellaswag", split="validation")
            print(f"✅ HellaSwag数据集加载成功，共{len(self.hellaswag_dataset)}个样本")
        except Exception as e:
            print(f"❌ 加载HellaSwag数据集失败: {e}")
            self.hellaswag_dataset = None

    def get_choice_probability(self, context, choice):
        """修复后的概率计算"""
        if self.hellaswag_dataset is None:
            return float('-inf')

        full_text = context + " " + choice

        try:
            # 🆕 修复tokenization逻辑
            context_tokens = self.tokenizer.encode(context, add_special_tokens=True)
            full_tokens = self.tokenizer.encode(full_text, add_special_tokens=True)

            # 🆕 正确计算choice部分的tokens
            # 找到context在full_tokens中的结束位置
            context_len = len(context_tokens)

            # 如果full_text比context长，那么choice部分就是后面的tokens
            if len(full_tokens) <= context_len:
                return float('-inf')  # choice为空

            choice_start_idx = context_len - 1  # 因为可能有重叠的tokens
            choice_tokens = full_tokens[choice_start_idx:]

            if len(choice_tokens) == 0:
                return float('-inf')

            # 🆕 更安全的模型推理
            input_ids = torch.tensor([full_tokens]).to(self.device)

            with torch.no_grad():
                try:
                    # 明确指定参数
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        use_cache=False,
                        return_dict=True
                    )
                    logits = outputs.logits
                except Exception as e:
                    print(f"模型推理失败: {e}")
                    return float('-inf')

            # 确保logits形状正确
            if logits.dim() == 3:
                logits = logits[0]  # [seq_len, vocab_size]

            # 🆕 更安全的概率计算
            if choice_start_idx >= logits.shape[0]:
                return float('-inf')

            choice_end_idx = min(choice_start_idx + len(choice_tokens), logits.shape[0])
            actual_choice_tokens = choice_tokens[:choice_end_idx - choice_start_idx]

            if len(actual_choice_tokens) == 0:
                return float('-inf')

            choice_logits = logits[choice_start_idx:choice_end_idx]
            choice_token_ids = torch.tensor(actual_choice_tokens).to(self.device)

            # 计算log概率
            log_probs = F.log_softmax(choice_logits, dim=-1)
            token_log_probs = log_probs.gather(1, choice_token_ids.unsqueeze(1)).squeeze(1)

            # 返回平均log概率
            avg_log_prob = token_log_probs.mean().item()
            return avg_log_prob

        except Exception as e:
            print(f"概率计算失败: {e}")
            return float('-inf')

    def evaluate_sample(self, sample, sample_idx=0):
        """评估单个样本，返回详细信息"""
        context = sample['ctx']
        endings = sample['endings']
        true_choice = int(sample['label'])

        # 🆕 构造完整的问题描述
        activity_label = sample.get('activity_label', 'Unknown')

        # 计算每个选择的概率
        choice_probs = []
        choice_details = []

        for i, ending in enumerate(endings):
            prob = self.get_choice_probability(context, ending)
            choice_probs.append(prob)
            choice_details.append({
                'choice_idx': i,
                'choice_text': ending,
                'probability': prob,
                'log_probability': prob
            })

        # 预测结果
        predicted_choice = np.argmax(choice_probs)
        is_correct = predicted_choice == true_choice

        # 🆕 构造详细结果
        detailed_result = {
            'sample_idx': sample_idx,
            'activity_label': activity_label,
            'context': context,
            'endings': endings,
            'true_choice_idx': true_choice,
            'true_choice_text': endings[true_choice] if 0 <= true_choice < len(endings) else "Invalid",
            'predicted_choice_idx': predicted_choice,
            'predicted_choice_text': endings[predicted_choice] if 0 <= predicted_choice < len(endings) else "Invalid",
            'is_correct': is_correct,
            'choice_probabilities': choice_probs,
            'choice_details': choice_details,
            'confidence': max(choice_probs) - sorted(choice_probs)[-2] if len(choice_probs) >= 2 else 0.0
            # 最高概率与第二高概率的差值
        }

        return detailed_result

    def evaluate(self, step):
        """进行HellaSwag评估，记录详细结果"""
        if self.hellaswag_dataset is None:
            return {"accuracy": 0.0, "total": 0, "correct": 0, "step": step}

        # 设置模型为评估模式
        was_training = self.model.training
        self.model.eval()

        # 随机选择样本进行评估（节省时间）
        import random
        eval_samples = random.sample(list(self.hellaswag_dataset),
                                     min(self.max_samples, len(self.hellaswag_dataset)))

        correct = 0
        total = 0
        step_detailed_results = []  # 本次评估的详细结果

        print(f"🎯 开始HellaSwag评估 (样本数: {len(eval_samples)})...")

        for sample_idx, sample in enumerate(eval_samples):
            try:
                detailed_result = self.evaluate_sample(sample, sample_idx)

                # 添加步数信息
                detailed_result['step'] = step
                detailed_result['timestamp'] = time.time()

                step_detailed_results.append(detailed_result)

                if detailed_result['is_correct']:
                    correct += 1
                total += 1

                # 🆕 打印前几个样本的详细信息
                if sample_idx < 3:  # 只打印前3个样本
                    print(f"\n📝 样本 {sample_idx + 1}:")
                    print(f"  活动类别: {detailed_result['activity_label']}")
                    print(f"  上下文: {detailed_result['context'][:100]}...")
                    print(f"  选项:")
                    for i, ending in enumerate(detailed_result['endings']):
                        marker = "✓" if i == detailed_result['true_choice_idx'] else " "
                        pred_marker = "→" if i == detailed_result['predicted_choice_idx'] else " "
                        prob = detailed_result['choice_probabilities'][i]
                        print(f"    {marker}{pred_marker} [{i}] {ending[:60]}... (概率: {prob:.4f})")

                    print(
                        f"  🎯 正确答案: [{detailed_result['true_choice_idx']}] {detailed_result['true_choice_text'][:60]}...")
                    print(
                        f"  🤖 预测答案: [{detailed_result['predicted_choice_idx']}] {detailed_result['predicted_choice_text'][:60]}...")
                    print(f"  ✅ 结果: {'正确' if detailed_result['is_correct'] else '错误'}")
                    print(f"  🎲 置信度: {detailed_result['confidence']:.4f}")

            except Exception as e:
                print(f"  ⚠️ 样本 {sample_idx} 评估失败: {e}")
                continue

        accuracy = correct / total if total > 0 else 0.0

        # 🆕 保存本次评估的详细结果
        self.detailed_results.extend(step_detailed_results)

        # 记录评估历史
        eval_result = {
            "step": step,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "timestamp": time.time(),
            "sample_count": len(step_detailed_results)
        }
        self.evaluation_history.append(eval_result)

        # 恢复模型的训练状态
        if was_training:
            self.model.train()

        print(f"\n📊 HellaSwag评估完成 - Step {step}: {accuracy:.4f} ({correct}/{total})")

        # 🆕 打印一些统计信息
        if step_detailed_results:
            avg_confidence = np.mean([r['confidence'] for r in step_detailed_results])
            correct_confidence = np.mean([r['confidence'] for r in step_detailed_results if r['is_correct']])
            wrong_confidence = np.mean([r['confidence'] for r in step_detailed_results if not r['is_correct']])

            print(f"📈 详细统计:")
            print(f"  平均置信度: {avg_confidence:.4f}")
            if correct > 0:
                print(f"  正确样本平均置信度: {correct_confidence:.4f}")
            if correct < total:
                print(f"  错误样本平均置信度: {wrong_confidence:.4f}")

        return eval_result

    def get_evaluation_history(self):
        """获取评估历史"""
        return self.evaluation_history

    def get_detailed_results(self, step=None):
        """获取详细结果"""
        if step is None:
            return self.detailed_results
        else:
            return [r for r in self.detailed_results if r['step'] == step]

    def save_evaluation_history(self, save_path):
        """保存评估历史到文件"""
        try:
            import json
            os.makedirs(save_path, exist_ok=True)

            # 保存简要历史
            history_file = os.path.join(save_path, "hellaswag_evaluation_history.json")
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(self.evaluation_history, f, indent=2, ensure_ascii=False)
            print(f"📁 HellaSwag评估历史已保存到: {history_file}")

        except Exception as e:
            print(f"❌ 保存HellaSwag评估历史失败: {e}")

    def save_detailed_results(self, save_path, step=None):
        """🆕 保存详细评估结果"""
        try:
            import json
            os.makedirs(save_path, exist_ok=True)

            # 获取要保存的结果
            if step is not None:
                results_to_save = self.get_detailed_results(step)
                detail_file = os.path.join(save_path, f"hellaswag_detailed_step_{step}.json")
            else:
                results_to_save = self.detailed_results
                detail_file = os.path.join(save_path, "hellaswag_detailed_all.json")

            # 保存详细结果
            with open(detail_file, 'w', encoding='utf-8') as f:
                json.dump(results_to_save, f, indent=2, ensure_ascii=False)
            print(f"📁 HellaSwag详细结果已保存到: {detail_file}")

            # 🆕 生成可读的报告
            self._generate_readable_report(save_path, results_to_save, step)

        except Exception as e:
            print(f"❌ 保存HellaSwag详细结果失败: {e}")

    def _generate_readable_report(self, save_path, results, step=None):
        """🆕 生成可读的评估报告"""
        try:
            if not results:
                return

            report_file = os.path.join(save_path,
                                       f"hellaswag_report_step_{step}.txt" if step else "hellaswag_report_all.txt")

            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("HellaSwag评估详细报告\n")
                f.write("=" * 80 + "\n\n")

                if step is not None:
                    f.write(f"训练步数: {step}\n")

                # 总体统计
                total_samples = len(results)
                correct_samples = sum(1 for r in results if r['is_correct'])
                accuracy = correct_samples / total_samples if total_samples > 0 else 0

                f.write(f"总样本数: {total_samples}\n")
                f.write(f"正确数量: {correct_samples}\n")
                f.write(f"准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n")

                # 置信度统计
                if results:
                    confidences = [r['confidence'] for r in results]
                    correct_confidences = [r['confidence'] for r in results if r['is_correct']]
                    wrong_confidences = [r['confidence'] for r in results if not r['is_correct']]

                    f.write("置信度统计:\n")
                    f.write(f"  平均置信度: {np.mean(confidences):.4f}\n")
                    if correct_confidences:
                        f.write(f"  正确样本平均置信度: {np.mean(correct_confidences):.4f}\n")
                    if wrong_confidences:
                        f.write(f"  错误样本平均置信度: {np.mean(wrong_confidences):.4f}\n")
                    f.write("\n")

                # 按活动类别统计
                activity_stats = {}
                for r in results:
                    activity = r['activity_label']
                    if activity not in activity_stats:
                        activity_stats[activity] = {'total': 0, 'correct': 0}
                    activity_stats[activity]['total'] += 1
                    if r['is_correct']:
                        activity_stats[activity]['correct'] += 1

                f.write("按活动类别统计:\n")
                for activity, stats in sorted(activity_stats.items()):
                    acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
                    f.write(f"  {activity}: {stats['correct']}/{stats['total']} ({acc:.3f})\n")
                f.write("\n")

                # 详细样本信息
                f.write("=" * 80 + "\n")
                f.write("详细样本信息\n")
                f.write("=" * 80 + "\n\n")

                for i, r in enumerate(results):
                    f.write(f"样本 {i + 1} ({'✓' if r['is_correct'] else '✗'}):\n")
                    f.write(f"活动类别: {r['activity_label']}\n")
                    f.write(f"上下文: {r['context']}\n\n")

                    f.write("选项:\n")
                    for j, choice in enumerate(r['endings']):
                        marker = "→" if j == r['predicted_choice_idx'] else " "
                        true_marker = "✓" if j == r['true_choice_idx'] else " "
                        prob = r['choice_probabilities'][j]
                        f.write(f"  {true_marker}{marker} [{j}] {choice} (概率: {prob:.4f})\n")

                    f.write(f"\n正确答案: [{r['true_choice_idx']}] {r['true_choice_text']}\n")
                    f.write(f"预测答案: [{r['predicted_choice_idx']}] {r['predicted_choice_text']}\n")
                    f.write(f"置信度: {r['confidence']:.4f}\n")
                    f.write(f"结果: {'正确' if r['is_correct'] else '错误'}\n")
                    f.write("\n" + "-" * 40 + "\n\n")

            print(f"📁 可读报告已保存到: {report_file}")

        except Exception as e:
            print(f"❌ 生成可读报告失败: {e}")

    def analyze_errors(self, save_path=None):
        """🆕 分析错误样本"""
        wrong_samples = [r for r in self.detailed_results if not r['is_correct']]

        if not wrong_samples:
            print("🎉 没有错误样本！")
            return

        print(f"\n🔍 错误分析 (总错误数: {len(wrong_samples)}):")

        # 按活动类别分析错误
        error_by_activity = {}
        for sample in wrong_samples:
            activity = sample['activity_label']
            if activity not in error_by_activity:
                error_by_activity[activity] = []
            error_by_activity[activity].append(sample)

        print("\n按活动类别的错误分布:")
        for activity, samples in sorted(error_by_activity.items(), key=lambda x: len(x[1]), reverse=True):
            print(f"  {activity}: {len(samples)} 个错误")

        # 分析置信度
        wrong_confidences = [s['confidence'] for s in wrong_samples]
        print(f"\n错误样本置信度统计:")
        print(f"  平均置信度: {np.mean(wrong_confidences):.4f}")
        print(f"  最低置信度: {min(wrong_confidences):.4f}")
        print(f"  最高置信度: {max(wrong_confidences):.4f}")

        # 保存错误分析
        if save_path:
            try:
                import json
                os.makedirs(save_path, exist_ok=True)

                error_analysis = {
                    'total_errors': len(wrong_samples),
                    'error_by_activity': {k: len(v) for k, v in error_by_activity.items()},
                    'confidence_stats': {
                        'mean': np.mean(wrong_confidences),
                        'min': min(wrong_confidences),
                        'max': max(wrong_confidences),
                        'std': np.std(wrong_confidences)
                    },
                    'error_samples': wrong_samples
                }

                error_file = os.path.join(save_path, "error_analysis.json")
                with open(error_file, 'w', encoding='utf-8') as f:
                    json.dump(error_analysis, f, indent=2, ensure_ascii=False)
                print(f"📁 错误分析已保存到: {error_file}")

            except Exception as e:
                print(f"❌ 保存错误分析失败: {e}")

@dataclass
class OurArguments(TrainingArguments):
    # 添加任务相关参数
    # task_name: str = "MATH10K"  # 任务名称
    task_name: str = "COMMONSENSE170K"  # 任务名称
    # 全数据配置
    num_train: int = -1  # 使用最多的训练数据
    num_dev: int = -1  # 5k验证集
    num_eval: int = -1  # 下游任务使用全部测试数据
    num_train_sets: int = 1
    save_steps: int = 10000
    save_total_limit: int = 5

    num_train_epochs: float = 3.0

    # 生成相关参数
    sampling: bool = False
    temperature: float = 1.0
    num_beams: int = 1
    top_k: int = None
    top_p: float = 0.95
    max_new_tokens: int = 50
    eos_token: str = "\n"

    # 训练模式
    only_train_option: bool = True
    train_as_classification: bool = False
    generation: bool = False

    # 模型保存参数
    save_model_path: str = "/home/zhangchenhao/project/dfq_fine_tuning/qora_model"
    save_final_model: bool = True
    save_checkpoint_steps: int = 50
    save_tokenizer: bool = True
    push_to_hub: bool = False
    hub_model_id: str = None

    # 量子相关参数
    use_quantum: bool = True
    # [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    quantum_ffn_layers: List[int] = field(
        default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    quantum_attention_layers: List[int] = field(
        default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])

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

    hellaswag_eval_interval: int = 500  # HellaSwag评估间隔步数
    hellaswag_eval_samples: int = 100  # 每次评估的样本数
    enable_hellaswag_eval: bool = True  # 是否启用HellaSwag评估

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

class COMMONSENSE170KDataset(Dataset):
    """COMMONSENSE170K数据集处理类"""

    def __init__(self, data, tokenizer, max_length=512, split='train'):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 构建输入文本
        if 'question' in item and 'answer' in item:
            input_text = f"Question: {item['question']}\nAnswer: {item['answer']}"
        elif 'context' in item and 'completion' in item:
            input_text = f"{item['context']}{item['completion']}"
        elif 'text' in item:
            input_text = item['text']
        else:
            text_parts = []
            for key, value in item.items():
                if isinstance(value, str) and len(value.strip()) > 0:
                    text_parts.append(f"{key.title()}: {value}")
            input_text = "\n".join(text_parts)

        # 编码文本
        encoding = self.tokenizer(
            input_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze()
        }

class Framework:
    def __init__(self, args, task, exp_logger=None):
        self.args = args
        self.task = task
        self.exp_logger = exp_logger or logging.getLogger()
        self.model, self.tokenizer = self.load_model()

        # 训练相关属性
        self.train_dataset = None
        self.val_dataset = None
        self.train_dataloader = None
        self.val_dataloader = None
        self.optimizer = None
        self.scheduler = None
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')

        # 🆕 添加HellaSwag评估器
        self.hellaswag_evaluator = None
        self.hellaswag_eval_interval = 500  # 每500步评估一次
        # 在Framework类的__init__后添加
        debug_results = self.debug_model_step_by_step()
        print(f"调试结果: {debug_results}")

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

        if self.args.use_quantum:
            if hasattr(self.args, 'use_quantum_moe') and self.args.use_quantum_moe:
                print("开始量子MoE改造...")
                self.replace_with_hybrid_quantum_moe_layers(model)

            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        return model, tokenizer

    def freeze_classical_parameters(self, model):
        quantum_param_count = 0
        classical_param_count = 0
        frozen_count = 0
        trainable_count = 0

        for name, param in model.named_parameters():
            should_train = False

            # 量子参数（可训练）
            quantum_keywords = [
                'quantum_ffn', 'quantum_attention', 'quantum_transformer',
                'quantum_layer', 'quantum_circuit', 'proj_in', 'proj_out',
                'quantum_expert',
                'router',
                'quantum_scale', 'classical_scale'
            ]

            # 经典参数（冻结）
            classical_keywords = [
                'classical_expert',
                'self_attn', 'attention',
                'embed_tokens', 'embed_positions'
            ]

            is_quantum_param = any(keyword in name for keyword in quantum_keywords)
            is_classical_param = any(keyword in name for keyword in classical_keywords)

            if is_quantum_param:
                should_train = True
            elif is_classical_param:
                should_train = False
            elif any(ln in name for ln in ['layer_norm', 'layernorm', 'input_layernorm', 'post_attention_layernorm']):
                should_train = True  # LayerNorm通常保持可训练
            else:
                should_train = False

            param.requires_grad = should_train

            if should_train:
                trainable_count += 1
                if is_quantum_param:
                    quantum_param_count += param.numel()
            else:
                frozen_count += 1
                if is_classical_param:
                    classical_param_count += param.numel()

        print(f"参数冻结完成:")
        print(f"  - 可训练参数数量: {trainable_count}")
        print(f"  - 冻结参数数量: {frozen_count}")
        print(f"  - 可训练量子参数: {quantum_param_count:,}")
        print(f"  - 冻结经典参数: {classical_param_count:,}")

        return quantum_param_count, classical_param_count

    def replace_with_hybrid_quantum_moe_layers(self, model):
        print("🔧 replace_with_hybrid_quantum_moe_layers 被调用!")
        print(f"🔧 模型类型: {type(model).__name__}")
        print(f"🔧 模型配置: {type(model.config).__name__}")

        if hasattr(model.config, 'hidden_size') and hasattr(model.model, 'layers'):
            # LLaMA
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads
            layers = model.model.layers
        elif hasattr(model.config, 'hidden_size') and hasattr(model.model, 'decoder'):
            # OPT
            d_model = model.config.hidden_size
            n_heads = model.config.num_attention_heads
            layers = model.model.decoder.layers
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

    def save_checkpoint(self, step, save_dir, metrics=None,eval_metrics=None):
        """保存训练检查点"""
        checkpoint_path = os.path.join(save_dir, f"checkpoint-{step}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # 保存模型
        self.save_quantum_model(checkpoint_path, self.tokenizer, save_config=True)

        # 保存训练状态
        checkpoint_info = {
            "step": step,
            "metrics": metrics or {},
            "eval_metrics": eval_metrics or {},
            "args": vars(self.args)
        }

        import json
        with open(os.path.join(checkpoint_path, "checkpoint_info.json"), 'w') as f:
            json.dump(checkpoint_info, f, indent=2, default=str)

        print(f"📁 检查点已保存: {checkpoint_path}")

    def load_commonsense170k_dataset(self):
        """加载COMMONSENSE170K数据集"""
        print("🔄 加载COMMONSENSE170K数据集...")

        try:
            from datasets import load_dataset

            dataset_configs = [
                "commonsense_qa",
                "winogrande",
                "hellaswag",
                "arc",
                "openbookqa"
            ]

            all_train_data = []
            all_val_data = []

            for dataset_name in dataset_configs:
                try:
                    print(f"  加载 {dataset_name}...")
                    dataset = load_dataset(dataset_name)

                    train_data = self._process_dataset_format(dataset['train'], dataset_name)
                    val_data = self._process_dataset_format(
                        dataset['validation'] if 'validation' in dataset else dataset['train'],
                        dataset_name
                    )

                    # 🆕 根据配置决定使用多少数据
                    if self.args.num_train == -1:
                        # 使用全部训练数据
                        all_train_data.extend(train_data)
                        print(f"    - 训练数据: {len(train_data)} 条 (全部)")
                    else:
                        # 使用指定数量的数据
                        train_subset = train_data[:self.args.num_train // len(dataset_configs)]
                        all_train_data.extend(train_subset)
                        print(f"    - 训练数据: {len(train_subset)} 条 (限制)")

                    if self.args.num_dev == -1:
                        # 使用全部验证数据
                        all_val_data.extend(val_data)
                        print(f"    - 验证数据: {len(val_data)} 条 (全部)")
                    else:
                        # 使用指定数量的数据
                        val_subset = val_data[:self.args.num_dev // len(dataset_configs)]
                        all_val_data.extend(val_subset)
                        print(f"    - 验证数据: {len(val_subset)} 条 (限制)")

                except Exception as e:
                    print(f"  警告：无法加载 {dataset_name}: {e}")
                    continue

            if not all_train_data:
                print("  创建示例数据...")
                all_train_data, all_val_data = self._create_sample_commonsense_data()

        except Exception as e:
            print(f"  无法从Hub加载数据集: {e}")
            print("  创建示例数据...")
            all_train_data, all_val_data = self._create_sample_commonsense_data()

        # 🆕 数据量统计和调整
        total_train = len(all_train_data)
        total_val = len(all_val_data)

        print(f"  📊 数据统计:")
        print(f"    - 总训练数据: {total_train:,} 条")
        print(f"    - 总验证数据: {total_val:,} 条")

        # 根据数据量调整训练参数
        if total_train > 10000:
            estimated_steps_per_epoch = total_train // self.args.train_batch_size
            print(f"    - 预估每轮步数: {estimated_steps_per_epoch:,}")
            print(f"    - 预估总步数: {estimated_steps_per_epoch * self.args.num_train_epochs:,.0f}")

            # 自动调整max_steps如果需要
            estimated_total_steps = int(estimated_steps_per_epoch * self.args.num_train_epochs)
            if estimated_total_steps > self.args.max_steps:
                print(f"    ⚠️  预估总步数({estimated_total_steps:,})超过max_steps({self.args.max_steps:,})")
                print(f"    💡 建议将max_steps调整为: {estimated_total_steps}")

        # 创建数据集对象
        self.train_dataset = COMMONSENSE170KDataset(
            all_train_data,
            self.tokenizer,
            max_length=self.args.seq_len,
            split='train'
        )

        self.val_dataset = COMMONSENSE170KDataset(
            all_val_data,
            self.tokenizer,
            max_length=self.args.seq_len,
            split='validation'
        )

        print(f"  ✅ 最终训练数据: {len(self.train_dataset):,} 条")
        print(f"  ✅ 最终验证数据: {len(self.val_dataset):,} 条")

        return self.train_dataset, self.val_dataset

    def _process_dataset_format(self, dataset, dataset_name):
        """处理不同数据集的格式"""
        processed_data = []

        for item in dataset:
            processed_item = {}

            if dataset_name == "commonsense_qa":
                processed_item = {
                    'question': item.get('question', ''),
                    'answer': item['choices']['text'][
                        ord(item.get('answerKey', 'A')) - ord('A')] if 'choices' in item else '',
                    'context': f"Choices: {', '.join(item['choices']['text'])}" if 'choices' in item else ''
                }
            elif dataset_name == "winogrande":
                processed_item = {
                    'question': item.get('sentence', ''),
                    'answer': item.get('option1', '') if item.get('answer') == '1' else item.get('option2', ''),
                    'context': f"Options: {item.get('option1', '')} or {item.get('option2', '')}"
                }
            elif dataset_name == "hellaswag":
                processed_item = {
                    'context': item.get('ctx', ''),
                    'completion': item['endings'][int(item.get('label', 0))] if 'endings' in item else '',
                    'question': 'What happens next?'
                }
            else:
                processed_item = {key: str(value) for key, value in item.items() if
                                  isinstance(value, (str, int, float))}

            processed_data.append(processed_item)

        return processed_data

    def _create_sample_commonsense_data(self):
        """创建示例常识推理数据"""
        sample_data = [
            {
                'question': 'What do people usually do when they are tired?',
                'answer': 'They rest or sleep to recover energy.',
                'context': 'Common human behavior and physiology'
            },
            {
                'question': 'Why do objects fall down instead of up?',
                'answer': 'Due to gravity, which pulls objects toward the Earth.',
                'context': 'Basic physics and natural phenomena'
            },
            {
                'question': 'What happens when water reaches 100°C?',
                'answer': 'Water boils and turns into steam.',
                'context': 'Physical properties of water'
            },
            {
                'question': 'Why do people wear coats in winter?',
                'answer': 'To keep warm and protect themselves from cold weather.',
                'context': 'Human adaptation to weather conditions'
            },
            {
                'question': 'What is the primary function of the heart?',
                'answer': 'To pump blood throughout the body.',
                'context': 'Human anatomy and physiology'
            }
        ]

        train_data = sample_data * (self.args.num_train // len(sample_data) + 1)
        val_data = sample_data * (self.args.num_dev // len(sample_data) + 1)

        return train_data[:self.args.num_train], val_data[:self.args.num_dev]

    def setup_training(self):
        """设置训练组件"""
        # 创建数据加载器
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        self.val_dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.args.eval_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )

        # 设置优化器
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # 学习率调度器
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.args.max_steps // 10,
            num_training_steps=self.args.max_steps
        )

        print(f"✅ 训练设置完成，可训练参数数量: {len(trainable_params)}")

    def compute_loss(self, batch):
        """计算损失"""
        input_ids = batch['input_ids'].to(self.model.device)
        attention_mask = batch['attention_mask'].to(self.model.device)
        labels = batch['labels'].to(self.model.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False
        )

        loss = outputs.loss

        # 添加路由损失
        routing_loss = torch.tensor(0.0, device=loss.device)
        if hasattr(self.model, 'get_all_routing_info'):
            for name, param in self.model.named_modules():
                if hasattr(param, 'get_routing_loss'):
                    routing_loss += param.get_routing_loss()

        total_loss = loss + self.args.moe_routing_loss_weight * routing_loss

        return total_loss, loss, routing_loss

    def train_step(self, batch):
        """单步训练"""
        self.model.train()

        # 更新路由器步数
        if hasattr(self.model, 'update_all_routers'):
            self.model.update_all_routers()

        total_loss, lm_loss, routing_loss = self.compute_loss(batch)

        # 反向传播
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        return {
            'total_loss': total_loss.item(),
            'lm_loss': lm_loss.item(),
            'routing_loss': routing_loss.item(),
            'lr': self.scheduler.get_last_lr()[0]
        }

    def evaluate(self):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        total_lm_loss = 0
        total_routing_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_dataloader:
                total_loss_batch, lm_loss_batch, routing_loss_batch = self.compute_loss(batch)

                total_loss += total_loss_batch.item()
                total_lm_loss += lm_loss_batch.item()
                total_routing_loss += routing_loss_batch.item()
                num_batches += 1

                if num_batches >= 10:  # 限制评估批次
                    break

        return {
            'val_total_loss': total_loss / num_batches,
            'val_lm_loss': total_lm_loss / num_batches,
            'val_routing_loss': total_routing_loss / num_batches
        }

    def get_routing_statistics(self):
        """获取路由统计信息"""
        if hasattr(self.model, 'get_all_routing_info'):
            return self.model.get_all_routing_info()
        return {}

    def train(self):
        """主训练循环 - 包含HellaSwag评估"""
        print("🚀 开始训练...")

        self.model.train()

        for epoch in range(int(self.args.num_train_epochs)):
            self.epoch = epoch
            print(f"\n📚 Epoch {epoch + 1}/{int(self.args.num_train_epochs)}")

            progress_bar = tqdm(self.train_dataloader, desc=f"Training Epoch {epoch + 1}")

            for batch_idx, batch in enumerate(progress_bar):
                if self.step >= self.args.max_steps:
                    print(f"✅ 达到最大步数 {self.args.max_steps}，停止训练")
                    break

                # 训练步骤
                metrics = self.train_step(batch)
                self.step += 1

                # 更新进度条
                progress_bar.set_postfix({
                    'Loss': f"{metrics['total_loss']:.4f}",
                    'LM': f"{metrics['lm_loss']:.4f}",
                    'Route': f"{metrics['routing_loss']:.4f}",
                    'LR': f"{metrics['lr']:.2e}"
                })

                # 🆕 每500步进行HellaSwag评估
                if (
                        self.step % self.hellaswag_eval_interval == 0 or self.step == 1) and self.hellaswag_evaluator is not None:
                    hellaswag_result = self.hellaswag_evaluator.evaluate(self.step)

                    # 🆕 保存当前步骤的详细结果
                    if self.args.save_model_path:
                        detail_save_path = f"{self.args.save_model_path}_hellaswag_details"
                        self.hellaswag_evaluator.save_detailed_results(detail_save_path, self.step)

                    # 记录到日志
                    if hasattr(self, 'exp_logger'):
                        self.exp_logger.info(
                            f"HellaSwag - Step {self.step}: Accuracy={hellaswag_result['accuracy']:.4f}")

                # 定期评估和保存
                if self.step % self.args.save_steps == 0 or self.step == 1:
                    print(f"\n📊 Step {self.step} 评估...")

                    eval_metrics = self.evaluate()
                    routing_stats = self.get_routing_statistics()

                    print(f"  训练损失: {metrics['total_loss']:.4f}")
                    print(f"  验证损失: {eval_metrics['val_total_loss']:.4f}")
                    print(f"  学习率: {metrics['lr']:.2e}")

                    # 🆕 显示最近的HellaSwag结果
                    if self.hellaswag_evaluator and self.hellaswag_evaluator.evaluation_history:
                        latest_hellaswag = self.hellaswag_evaluator.evaluation_history[-1]
                        print(f"  HellaSwag准确率: {latest_hellaswag['accuracy']:.4f}")

                    if routing_stats:
                        print("  路由统计:")
                        for layer_name, stats in routing_stats.items():
                            if 'classical_ratio' in stats and 'quantum_ratio' in stats:
                                print(
                                    f"    {layer_name}: 经典={stats['classical_ratio']:.2f}, 量子={stats['quantum_ratio']:.2f}")

                    # 保存最佳模型
                    if eval_metrics['val_total_loss'] < self.best_val_loss:
                        self.best_val_loss = eval_metrics['val_total_loss']
                        if self.args.save_model_path:
                            checkpoint_path = f"{self.args.save_model_path}_step_{self.step}"

                            # 🆕 保存HellaSwag评估历史和详细结果
                            if self.hellaswag_evaluator:
                                self.hellaswag_evaluator.save_evaluation_history(checkpoint_path)
                                detail_save_path = f"{self.args.save_model_path}_hellaswag_details"
                                self.hellaswag_evaluator.save_detailed_results(detail_save_path)
                                # 🆕 进行错误分析
                                self.hellaswag_evaluator.analyze_errors(detail_save_path)

                if self.step >= self.args.max_steps:
                    break

            if self.step >= self.args.max_steps:
                break

        # 保存最终模型
        if self.args.save_final_model:
            final_path = f"{self.args.save_model_path}_final"

            # 🆕 保存最终的HellaSwag评估历史和详细结果
            if self.hellaswag_evaluator:
                self.hellaswag_evaluator.save_evaluation_history(final_path)
                detail_save_path = f"{self.args.save_model_path}_hellaswag_details"
                self.hellaswag_evaluator.save_detailed_results(detail_save_path)
                self.hellaswag_evaluator.analyze_errors(detail_save_path)

                print(f"\n🎯 最终HellaSwag评估统计:")
                if self.hellaswag_evaluator.evaluation_history:
                    final_acc = self.hellaswag_evaluator.evaluation_history[-1]['accuracy']
                    print(f"  最终准确率: {final_acc:.4f}")
                print(f"  总评估次数: {len(self.hellaswag_evaluator.evaluation_history)}")
                print(f"  详细样本数: {len(self.hellaswag_evaluator.detailed_results)}")

    def setup_hellaswag_evaluator(self):
        """设置HellaSwag评估器"""
        try:
            self.hellaswag_evaluator = HellaSwagEvaluator(
                model=self.model,
                tokenizer=self.tokenizer,
                device=next(self.model.parameters()).device,
                max_samples=100  # 每次评估100个样本，可根据需要调整
            )
            print("✅ HellaSwag评估器初始化成功")
        except Exception as e:
            print(f"❌ HellaSwag评估器初始化失败: {e}")
            self.hellaswag_evaluator = None

    def debug_model_step_by_step(self):
        """逐步调试模型问题"""

        print("🔍 Step 1: 测试原始未改造的LLaMA-7B")
        original_accuracy = self.test_original_llama()

        print("🔍 Step 2: 测试改造后但强制经典路径的模型")
        classical_accuracy = self.test_forced_classical()

        print("🔍 Step 3: 测试路由逻辑")
        self.debug_routing_logic()

        print("🔍 Step 4: 测试HellaSwag评估函数")
        self.debug_hellaswag_evaluation()

        return {
            'original': original_accuracy,
            'classical': classical_accuracy
        }

    def test_original_llama(self):
        """测试完全未改造的原始LLaMA"""
        print("  加载原始LLaMA-7B...")

        # 临时保存当前模型
        current_model = self.model

        # 加载原始模型（不进行任何改造）
        original_args = copy.deepcopy(self.args)
        original_args.use_quantum = False
        original_args.use_quantum_moe = False

        config = AutoConfig.from_pretrained(self.args.model_name)
        original_model = AutoModelForCausalLM.from_pretrained(
            self.args.model_name,
            config=config,
            torch_dtype=torch.float32,
        ).to(self.model.device)

        # 测试HellaSwag
        evaluator = HellaSwagEvaluator(original_model, self.tokenizer,
                                       self.model.device, max_samples=50)
        result = evaluator.evaluate(0)

        print(f"  ✅ 原始LLaMA-7B准确率: {result['accuracy']:.4f}")

        # 恢复当前模型
        self.model = current_model
        del original_model
        torch.cuda.empty_cache()

        return result['accuracy']

    def test_forced_classical(self):
        """测试强制经典路径"""
        print("  测试改造后的强制经典路径...")

        # 确保在强制经典模式
        if hasattr(self.model, 'get_all_routing_info'):
            routing_info = self.model.get_all_routing_info()
            print(f"  当前路由信息: {routing_info}")

        # 测试HellaSwag
        evaluator = HellaSwagEvaluator(self.model, self.tokenizer,
                                       self.model.device, max_samples=50)
        result = evaluator.evaluate(0)

        print(f"  ✅ 强制经典路径准确率: {result['accuracy']:.4f}")
        return result['accuracy']

    def debug_routing_logic(self):
        """调试路由逻辑"""
        print("  🔍 调试路由逻辑...")

        # 创建测试输入
        test_input = torch.randn(2, 10, 4096).to(self.model.device)  # [batch, seq, hidden]

        # 找到MoE层
        layers = self.model.model.layers if hasattr(self.model.model, 'layers') else self.model.model.decoder.layers

        for i, layer in enumerate(layers[:3]):  # 测试前3层
            if hasattr(layer, 'ffn') and hasattr(layer.ffn, 'router'):
                print(f"    测试第{i}层路由...")

                with torch.no_grad():
                    routing_weights, routing_loss, phase, temperature = layer.ffn.router(test_input)

                    print(f"      阶段: {phase}")
                    print(f"      路由权重形状: {routing_weights.shape}")
                    print(f"      经典权重: {routing_weights[:, :, 0].mean():.4f}")
                    print(f"      量子权重: {routing_weights[:, :, 1].mean():.4f}")

                    # 测试专家输出
                    classical_output = layer.ffn._forward_classical_expert(test_input)
                    print(f"      经典专家输出形状: {classical_output.shape}")
                    print(f"      经典专家输出范围: [{classical_output.min():.4f}, {classical_output.max():.4f}]")

    def debug_hellaswag_evaluation(self):
        """调试HellaSwag评估"""
        print("  🔍 调试HellaSwag评估...")

        # 创建简单测试样例
        test_sample = {
            'ctx': 'A person is walking down the street.',
            'endings': [
                'They continue walking.',
                'They start flying.',
                'They turn into a dragon.',
                'They sit down on a bench.'
            ],
            'label': '0',  # 第一个选项是最合理的
            'activity_label': 'test'
        }

        evaluator = HellaSwagEvaluator(self.model, self.tokenizer, self.model.device, max_samples=1)

        print("    测试样例:")
        print(f"      上下文: {test_sample['ctx']}")
        for i, ending in enumerate(test_sample['endings']):
            print(f"      选项{i}: {ending}")
        print(f"      正确答案: {test_sample['label']}")

        # 逐步调试概率计算
        context = test_sample['ctx']
        for i, choice in enumerate(test_sample['endings']):
            prob = evaluator.get_choice_probability(context, choice)
            print(f"      选项{i}概率: {prob:.6f}")

        # 完整评估
        detailed_result = evaluator.evaluate_sample(test_sample, 0)
        print(f"    预测结果: 选项{detailed_result['predicted_choice_idx']}")
        print(f"    是否正确: {detailed_result['is_correct']}")


def main():
    """主函数"""
    print("🌟 量子增强语言模型训练开始")

    # 解析参数
    args = parse_args()
    filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
    exp_logger = ExperimentLogger(
        base_log_dir="./logs",
        experiment_name="",
        filename_without_ext=filename_without_ext
    )

    # 保存实验配置
    exp_logger.save_config(args)

    # 设置随机种子
    set_seed(args.seed)

    # 打印配置信息
    print("\n📋 训练配置:")
    print(f"  模型: {args.model_name}")
    print(f"  任务: {args.task_name}")
    print(f"  训练数据量: {args.num_train}")
    print(f"  验证数据量: {args.num_dev}")
    print(f"  最大步数: {args.max_steps}")
    print(f"  批次大小: {args.train_batch_size}")
    print(f"  学习率: {args.learning_rate}")
    print(f"  序列长度: {args.seq_len}")
    print(f"  量子比特数: {args.n_qubits}")
    print(f"  量子设备: {args.q_device}")
    print(f"  使用量子MoE: {getattr(args, 'use_quantum_moe', False)}")
    print(f"  HellaSwag评估间隔: 500步")  # 🆕 添加

    try:
        # 1. 创建框架实例（加载模型）
        print("\n🔧 初始化框架...")
        framework = Framework(args, task=args.task_name, exp_logger=exp_logger)

        # 2. 加载数据集
        print("\n📚 加载数据集...")
        framework.load_commonsense170k_dataset()

        # 3. 设置训练组件
        print("\n⚙️ 设置训练组件...")
        framework.setup_training()

        # 🆕 4. 设置HellaSwag评估器
        print("\n🎯 设置HellaSwag评估器...")
        framework.setup_hellaswag_evaluator()

        # 5. 开始训练
        print("\n🚀 开始训练...")
        framework.train()

        print("\n🎊 训练完成！")

    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        if hasattr(framework, 'args') and getattr(framework.args, 'save_on_interrupt', False):
            print("💾 保存中断时的模型状态...")
            try:
                interrupt_path = f"{framework.args.save_model_path}_interrupted"
                framework.save_checkpoint(interrupt_path, {}, {})
                # 🆕 保存HellaSwag评估历史
                if hasattr(framework, 'hellaswag_evaluator') and framework.hellaswag_evaluator:
                    framework.hellaswag_evaluator.save_evaluation_history(interrupt_path)
                print(f"✅ 中断状态已保存到: {interrupt_path}")
            except Exception as e:
                print(f"❌ 保存中断状态失败: {e}")

    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

        # 尝试保存错误时的状态
        if 'framework' in locals() and hasattr(framework, 'args'):
            try:
                error_path = f"{framework.args.save_model_path}_error"
                framework.save_checkpoint(error_path, {}, {})
                # 🆕 保存HellaSwag评估历史
                if hasattr(framework, 'hellaswag_evaluator') and framework.hellaswag_evaluator:
                    framework.hellaswag_evaluator.save_evaluation_history(error_path)
                print(f"💾 错误状态已保存到: {error_path}")
            except Exception as save_error:
                print(f"❌ 无法保存错误状态: {save_error}")

        # 重新抛出异常以便调试
        raise e

if __name__ == "__main__":
    main()
