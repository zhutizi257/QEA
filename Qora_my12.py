# 这个是我要修改的文件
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

from transformers import DataCollatorForLanguageModeling

from utils.tasks import get_task  # 需要将任务处理代码放入utils/tasks.py
from utils.metrics import calculate_metric  # 需要将评估代码放入utils/metrics.py
from utils.utils import encode_prompt, Prediction
from transformers.trainer_utils import speed_metrics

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
# name = "/home/zhangchenhao/project/pretrained_model/Opt"
wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-103-raw-v1"
n_b = 1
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
        self.force_classical_steps = 0  # 0-1万步：强制经典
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
    
    # ⚠️ 签名与 HF LlamaDecoderLayer.forward 对齐；严格透传 position_embeddings / cache_position
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ):
        residual = hidden_states

        # 前置 LayerNorm
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        elif hasattr(self, 'self_attn_layer_norm'):
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # 🔧 兜底：如果 position_ids 误传成 1D，把它扩成 [bs, seq]
        if position_ids is not None and position_ids.dim() == 1:
            bs = hidden_states.shape[0]
            position_ids = position_ids.unsqueeze(0).expand(bs, -1)

        # 注意力
        if self.quantize_attention:
            try:
                # 自定义量子注意力不使用 RoPE，这里忽略 position_embeddings / cache_position
                attn_output = self.attention(hidden_states, attention_mask)
                hidden_states = residual + (self.attn_scale * attn_output if self.attn_scale is not None else attn_output)
                attn_weights = None
                present_key_value = None
            except Exception as e:
                print(f"局部量子注意力错误: {e}")
                if not hasattr(self, '_fallback_attention'):
                    self._fallback_attention = nn.MultiheadAttention(
                        self.d_model, self.n_heads, batch_first=True
                    ).to(hidden_states.device)
                fallback_output, _ = self._fallback_attention(hidden_states, hidden_states, hidden_states)
                hidden_states = residual + fallback_output
                attn_weights = None
                present_key_value = None
        else:
            # 经典注意力（HF 实现），严格透传新增参数
            attention_outputs = self.attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,  # ✅ 兼容 v4.45+ 的外部 RoPE 路径
                **kwargs,
            )

            if isinstance(attention_outputs, tuple):
                hidden_states = attention_outputs[0]
                attn_weights = attention_outputs[1] if output_attentions else None
                present_key_value = attention_outputs[-1] if use_cache else None
            else:
                hidden_states = attention_outputs
                attn_weights = None
                present_key_value = None

        # 残差
        hidden_states = residual + hidden_states

        # FFN 前置 LN
        residual = hidden_states
        if hasattr(self, 'post_attention_layernorm'):
            hidden_states = self.post_attention_layernorm(hidden_states)
        elif hasattr(self, 'final_layer_norm'):
            hidden_states = self.final_layer_norm(hidden_states)

        # FFN / MoE
        routing_loss = torch.tensor(0.0, device=hidden_states.device)
        # 从 kwargs 读取自定义开关（保持向后兼容）
        force_evaluation_mode = kwargs.pop("force_evaluation_mode", False)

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
                scale = self.ffn_scale if self.ffn_scale is not None else 1.0
                hidden_states = residual + scale * ffn_output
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

        # 按 HF 预期返回；不把 routing_loss 塞入返回元组，避免上游解包不匹配
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_weights,)
        if use_cache:
            outputs += (present_key_value,)

        return outputs
  
@dataclass
class OurArguments(TrainingArguments):
    # 添加任务相关参数
    # task_name: str = "MATH10K"  # 任务名称
    task_name: str = "COMMONSENSE170K"  # 任务名称
    # 全数据配置
    num_train: int = 10000  # 使用最多的训练数据
    num_dev: int = 100  # 5k验证集
    num_eval: int = 0  # 下游任务使用全部测试数据
    num_train_sets: int = 1
    save_steps: int = 10000
    save_total_limit: int = 2

    num_train_epochs: float = 1.0

    # 生成相关参数
    sampling: bool = False
    temperature: float = 1.0
    num_beams: int = 1
    top_k: int = None
    top_p: float = 0.95
    max_new_tokens: int = 50
    eos_token: str = "\n"

    verbose: bool = False

    # 训练模式
    only_train_option: bool = True
    train_as_classification: bool = False
    generation: bool = False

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

    max_steps: int = 10000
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

    save_model: bool = True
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

class EvaluationCallback(TrainerCallback):
    """每N步进行下游任务评估的回调"""
    
    def __init__(self, framework, exp_logger=None, eval_steps=500):
        self.framework = framework
        self.exp_logger = exp_logger
        self.eval_steps = eval_steps
        self.evaluation_results = []
        
        # 预先准备下游评估任务
        self.downstream_tasks = [
            "HellaSwagTest",
            "ARCETest", 
            "ARCCTest",
        ]
        self.downstream_datasets = {}
        
        # 预加载评估数据集
        for task_name in self.downstream_tasks:
            try:
                eval_task = get_task(task_name)
                _, _, eval_test_sets = eval_task.sample_train_sets(
                    num_train=0,
                    num_eval=50,  # 使用较小的评估集以节省时间
                    num_train_sets=1,
                    seed=42
                )
                self.downstream_datasets[task_name] = eval_test_sets[0]
                print(f"✅ 预加载评估数据集: {task_name}")
                
                # 🆕 使用正确的方法名
                if self.exp_logger:
                    self.exp_logger.info(f"预加载评估数据集: {task_name}, 样本数: {len(eval_test_sets[0])}")
                    
            except Exception as e:
                print(f"❌ 预加载{task_name}失败: {e}")
                if self.exp_logger:
                    self.exp_logger.error(f"预加载{task_name}失败: {e}")
    
    def on_step_end(self, args, state, control, **kwargs):
        """每步结束时检查是否需要评估"""
        if state.global_step % self.eval_steps == 0 and state.global_step > 0:
            print(f"\n🔍 步数 {state.global_step}: 开始下游任务评估...")
            
            # 🆕 记录开始评估到日志
            if self.exp_logger:
                self.exp_logger.info(f"======== 步数 {state.global_step} 下游任务评估 ========")
            
            step_results = {
                "step": state.global_step,
                "train_loss": state.log_history[-1].get("train_loss", 0) if state.log_history else 0,
                "downstream_results": {}
            }
            
            # 临时切换到评估模式
            self.framework.model.eval()
            
            # 收集所有任务的指标
            step_metrics = {}
            
            for task_name in self.downstream_tasks:
                if task_name in self.downstream_datasets:
                    try:
                        eval_samples = self.downstream_datasets[task_name]
                        task_metrics = self.framework.evaluate([], eval_samples)
                        main_metric = task_metrics.get('accuracy', list(task_metrics.values())[0])
                        step_results["downstream_results"][task_name] = main_metric
                        print(f"   📊 {task_name}: {main_metric:.4f}")
                        
                        # 🆕 收集指标到字典中
                        step_metrics[f"{task_name}_accuracy"] = main_metric
                        
                        # 🆕 记录每个任务结果到日志
                        if self.exp_logger:
                            self.exp_logger.info(f"   {task_name}: {main_metric:.4f}")
                            
                    except Exception as e:
                        print(f"   ❌ {task_name} 评估失败: {e}")
                        step_results["downstream_results"][task_name] = 0.0
                        step_metrics[f"{task_name}_accuracy"] = 0.0
                        
                        # 🆕 记录错误到日志
                        if self.exp_logger:
                            self.exp_logger.error(f"{task_name} 评估失败: {e}")
            
            # 计算平均性能
            if step_results["downstream_results"]:
                avg_performance = np.mean(list(step_results["downstream_results"].values()))
                step_results["avg_downstream_performance"] = avg_performance
                print(f"   📈 平均下游性能: {avg_performance:.4f}")
                
                # 🆕 添加平均性能到指标中
                step_metrics["avg_downstream_performance"] = avg_performance
                
                # 🆕 记录平均性能到日志
                if self.exp_logger:
                    self.exp_logger.info(f"   平均下游性能: {avg_performance:.4f}")
            
            # 🆕 使用log_metrics方法记录所有指标
            if self.exp_logger and step_metrics:
                self.exp_logger.log_metrics(state.global_step, step_metrics)
            
            self.evaluation_results.append(step_results)
            
            # 切换回训练模式
            self.framework.model.train()
            
            # 保存中间结果
            self._save_intermediate_results()
            
            # 🆕 记录评估完成到日志
            if self.exp_logger:
                self.exp_logger.info(f"======== 步数 {state.global_step} 评估完成 ========\n")
    
    def _save_intermediate_results(self):
        """保存中间评估结果"""
        import json
        results_file = "./training_evaluation_results.json"
        try:
            with open(results_file, 'w') as f:
                json.dump(self.evaluation_results, f, indent=2)
            print(f"💾 评估结果已保存到: {results_file}")
            
            # 🆕 记录保存成功到日志
            if self.exp_logger:
                self.exp_logger.info(f"中间评估结果已保存到: {results_file}")
                
        except Exception as e:
            print(f"❌ 保存评估结果失败: {e}")
            # 🆕 记录保存失败到日志
            if self.exp_logger:
                self.exp_logger.error(f"保存评估结果失败: {e}")

class QuantumTrainer(transformers.Trainer):
    def __init__(self, quantum_framework, exp_logger=None, *args, **kwargs):
        # 🔥 在初始化前设置正确的设备
        model = kwargs.get('model')
        if model is not None:
            try:
                # 获取模型当前设备
                current_device = next(model.parameters()).device
                print(f"🔍 模型当前设备: {current_device}")
                
                # 🔥 修改TrainingArguments中的device设置
                training_args = kwargs.get('args')
                if training_args is not None:
                    if hasattr(training_args, 'device'):
                        training_args.device = current_device
                    print(f"🔧 设置训练设备为: {current_device}")
            except Exception as e:
                print(f"⚠️ 获取模型设备失败: {e}")
        
        super().__init__(*args, **kwargs)
        self.quantum_framework = quantum_framework
        self.routing_losses = []
        self.exp_logger = exp_logger
        # self.evaluation_callback = EvaluationCallback(quantum_framework, exp_logger, eval_steps=500)

    def _move_model_to_device(self, model, device):
        """🔥 重写此方法，避免不必要的设备移动"""
        try:
            current_device = next(model.parameters()).device
            print(f"🔍 _move_model_to_device: 模型在{current_device}, 目标设备{device}")
            
            # 🔥 如果模型已经在合适的设备上，就不移动
            if str(current_device) == str(device) or "cuda" in str(current_device):
                print("✅ 模型已在正确设备，跳过移动")
                return model
            else:
                print("🔄 需要移动模型设备")
                return super()._move_model_to_device(model, device)
        except Exception as e:
            print(f"⚠️ 设备移动检查失败: {e}，跳过移动")
            return model
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        重写损失计算，添加量子MoE路由损失
        使用**kwargs来兼容不同版本的transformers
        """
        # 更新量子MoE路由器步数
        if hasattr(model, 'update_all_routers'):
            model.update_all_routers()
        
        # 获取labels
        labels = inputs.get("labels")
        if labels is not None:
            labels = inputs.pop("labels")
        
        outputs = model(**inputs)
        
        if labels is not None:
            # 计算语言模型损失
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 只计算非-100的token的损失
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            lm_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        else:
            # 如果没有labels，使用默认损失
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                lm_loss = outputs.loss
            else:
                lm_loss = torch.tensor(0.0, device=outputs.logits.device, requires_grad=True)
        
        # 添加路由损失
        total_routing_loss = 0.0
        routing_loss_count = 0
        
        # 收集所有层的路由损失
        for name, module in model.named_modules():
            if hasattr(module, 'get_routing_loss'):
                routing_loss = module.get_routing_loss()
                if routing_loss is not None and routing_loss.requires_grad:
                    total_routing_loss += routing_loss
                    routing_loss_count += 1
        
        # 最终损失
        total_loss = lm_loss
        if routing_loss_count > 0:
            avg_routing_loss = total_routing_loss / routing_loss_count
            routing_weight = getattr(self.quantum_framework.args, 'moe_routing_loss_weight', 0.01)
            total_loss = lm_loss + routing_weight * avg_routing_loss
            
            # 记录路由损失用于监控
            self.routing_losses.append(avg_routing_loss.item())
        
        return (total_loss, outputs) if return_outputs else total_loss

    # def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    #     """
    #     🔧 彻底修复position_ids维度问题
    #     """
    #     # 🆕 完全移除position_ids，让模型自动生成
    #     if 'position_ids' in inputs:
    #         del inputs['position_ids']
        
    #     # 获取labels
    #     labels = inputs.get("labels")
    #     if labels is not None:
    #         labels = inputs.pop("labels")
        
    #     # 前向传播
    #     try:
    #         outputs = model(**inputs)
    #     except Exception as e:
    #         print(f"模型前向传播错误: {e}")
    #         # 如果还是有问题，尝试最小化输入
    #         minimal_inputs = {
    #             'input_ids': inputs['input_ids'],
    #             'attention_mask': inputs.get('attention_mask', None)
    #         }
    #         outputs = model(**minimal_inputs)
        
    #     if labels is not None:
    #         # 标准的语言模型损失
    #         logits = outputs.logits
    #         shift_logits = logits[..., :-1, :].contiguous()
    #         shift_labels = labels[..., 1:].contiguous()
            
    #         loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
    #         loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    #     else:
    #         if hasattr(outputs, 'loss') and outputs.loss is not None:
    #             loss = outputs.loss
    #         else:
    #             loss = torch.tensor(0.0, device=outputs.logits.device, requires_grad=True)
        
    #     return (loss, outputs) if return_outputs else loss
    
    def log(self, logs):
        """添加量子相关的日志"""
        # 添加路由损失到日志
        if self.routing_losses:
            logs["routing_loss"] = sum(self.routing_losses[-10:]) / len(self.routing_losses[-10:])
        
        # 添加路由统计信息
        if hasattr(self.model, 'get_all_routing_info'):
            routing_info = self.model.get_all_routing_info()
            if routing_info:
                # 计算平均专家使用率
                classical_usage = []
                quantum_usage = []
                for layer_info in routing_info.values():
                    if 'classical_ratio' in layer_info:
                        classical_usage.append(layer_info['classical_ratio'])
                    if 'quantum_ratio' in layer_info:
                        quantum_usage.append(layer_info['quantum_ratio'])
                
                if classical_usage:
                    logs["avg_classical_usage"] = sum(classical_usage) / len(classical_usage)
                if quantum_usage:
                    logs["avg_quantum_usage"] = sum(quantum_usage) / len(quantum_usage)
        
        super().log(logs)

class Framework:
    def __init__(self, args, task, exp_logger=None):
        self.args = args
        self.task = task
        self.exp_logger = exp_logger or logging.getLogger()
        self.model, self.tokenizer = self.load_model()

    def forward(self, input_ids, option_len=None, generation=False):
        input_ids = torch.tensor([input_ids]).to(self.model.device)

        if generation:
            args = self.args
            outputs = self.model.generate(
                input_ids=input_ids,
                do_sample=args.sampling,
                temperature=args.temperature,
                num_beams=args.num_beams,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)),
                num_return_sequences=1,
                eos_token_id=[
                    self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1],
                    self.tokenizer.eos_token_id
                ]
            )
            output_text = self.tokenizer.decode(outputs[0][input_ids.size(1):], skip_special_tokens=True).strip()
            return output_text
        else:
            with torch.inference_mode():
                self.model.eval()
                logits = self.model(input_ids=input_ids).logits
            labels = input_ids[0, 1:]
            logits = logits[0, :-1]
            log_probs = F.log_softmax(logits, dim=-1)
            selected_log_probs = log_probs[torch.arange(len(labels)).to(labels.device), labels]
            selected_log_probs = selected_log_probs.cpu().detach()
            return selected_log_probs[-option_len:]

    # 添加单样本预测方法
    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        verbose = verbose or self.args.verbose
        if verbose:
            logger.info("========= Example =========")
            logger.info(f"Candidate: {eval_sample.candidates}")
            logger.info(f"Correct candidate: {eval_sample.correct_candidate}")

        encoded_candidates, option_lens = encode_prompt(
            self.task, self.task.get_template(), train_samples, eval_sample,
            self.tokenizer, max_length=self.args.max_length,
            generation=self.task.generation,
            max_new_tokens=self.args.max_new_tokens
        )

        outputs = []
        if self.task.generation:
            # 生成任务
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                logger.info("=== Prompt ===")
                logger.info(self.tokenizer.decode(encoded_candidates[0]))
                logger.info(f"Output: {output_text}")
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # 分类任务
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    logger.info(f"=== Candidate {candidate_id} ===")
                    logger.info(self.tokenizer.decode(encoded_candidate))
                    logger.info(f"Log probabilities: {selected_log_probs}")
                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": None})

            scores = [x['log_probs'].mean().item() for x in outputs]

            if isinstance(eval_sample.correct_candidate, list):
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))

    # 添加任务评估方法
    def evaluate(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """任务导向的评估函数"""
        self.model.eval()
        with torch.no_grad():
            if one_train_set_per_eval_sample:
                logger.info(f"每个评估样本使用独立的训练集，共{len(eval_samples)}个评估样本")
            else:
                logger.info(f"使用{len(train_samples)}个训练样本评估{len(eval_samples)}个样本")

            predictions = []
            for eval_id, eval_sample in enumerate(tqdm(eval_samples, desc="任务评估")):
                predictions.append(
                    self.one_step_pred(
                        train_samples[eval_id] if one_train_set_per_eval_sample else train_samples,
                        eval_sample,
                        verbose=(eval_id < 3)
                    )
                )

            # 计算指标
            metric_name = getattr(self.task, "metric_name", "accuracy")
            metrics = {metric_name: calculate_metric(predictions, metric_name)}

        self.model.train()
        return metrics

    def load_model(self):
        print("加载分词")

        from transformers import LlamaTokenizer
        # print("加载模型")
        
        # if 'llama' in self.args.model_name.lower():
        #     from transformers import LlamaTokenizer
        #     tokenizer = LlamaTokenizer.from_pretrained(self.args.model_name)
        # elif 'opt' in self.args.model_name.lower():
        #     from transformers import GPT2Tokenizer
        #     tokenizer = GPT2Tokenizer.from_pretrained(self.args.model_name)
        # else:
        #     # 通用方法，使用慢速 tokenizer
        #     tokenizer = AutoTokenizer.from_pretrained(
        #         self.args.model_name,
        #         use_fast=False
        #     )

        # 设置pad_token_id（GPT2原本没有pad_token）
        # if tokenizer.pad_token is None:
        #     tokenizer.pad_token = tokenizer.eos_token
        
        with count_time("Loading model"):
            # load_8bit = True
            tokenizer = LlamaTokenizer.from_pretrained(self.args.model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                self.args.model_name,
                torch_dtype=torch.float32,
                device_map="cuda",
                trust_remote_code=True,
            )

            # 移到CPU
            # device = torch.device(device111)
            # model = model.to(device)
            model.eval()

        if self.args.use_quantum:
            if hasattr(self.args, 'use_quantum_moe') and self.args.use_quantum_moe:
                print("开始量子MoE改造...")
                self.replace_with_hybrid_quantum_moe_layers(model)

            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        return model, tokenizer
    
    # def freeze_classical_parameters(self, model):
    #     quantum_param_count = 0
    #     classical_param_count = 0
    #     frozen_count = 0
    #     trainable_count = 0

    #     for name, param in model.named_parameters():
    #         should_train = False

    #         # 🔧 更宽松的策略，避免梯度断裂
    #         quantum_keywords = [
    #             'quantum_ffn', 'quantum_attention', 'quantum_transformer',
    #             'quantum_layer', 'quantum_circuit', 'proj_in', 'proj_out',
    #             'quantum_expert', 'router', 'quantum_scale', 'classical_scale',
    #             'gate', 'scale'
    #         ]

    #         # 🆕 必须保持可训练的参数（更广泛）
    #         always_trainable = [
    #             'layer_norm', 'layernorm', 'input_layernorm', 
    #             'post_attention_layernorm', 'final_layer_norm',
    #             'self_attn_layer_norm', 'ln_', 'norm'
    #         ]

    #         is_quantum_param = any(keyword in name for keyword in quantum_keywords)
    #         is_always_trainable = any(keyword in name for keyword in always_trainable)

    #         # 🆕 更保守的冻结策略
    #         if is_quantum_param or is_always_trainable:
    #             should_train = True
    #         elif 'embed_tokens' in name or 'lm_head' in name:
    #             should_train = False  # 只冻结明确可以冻结的
    #         else:
    #             should_train = True  # 🔧 默认保持可训练，避免梯度问题

    #         param.requires_grad = should_train

    #         if should_train:
    #             trainable_count += 1
    #             if is_quantum_param:
    #                 quantum_param_count += param.numel()
    #         else:
    #             frozen_count += 1
    #             classical_param_count += param.numel()

    #     print(f"🔧 修复后的参数冻结:")
    #     print(f"  - 可训练参数数量: {trainable_count}")
    #     print(f"  - 冻结参数数量: {frozen_count}")
    #     print(f"  - 可训练量子参数: {quantum_param_count:,}")
    #     print(f"  - 冻结经典参数: {classical_param_count:,}")

    #     return quantum_param_count, classical_param_count

    # def freeze_classical_parameters(self, model):
    #     """精准的参数冻结策略"""
    #     print("\n🔧 开始精准参数冻结...")
        
    #     quantum_param_count = 0
    #     classical_param_count = 0
    #     frozen_count = 0
    #     trainable_count = 0
        
    #     # 🆕 首先确定哪些层是量子层
    #     quantum_layer_indices = self._get_quantum_layer_indices(model)
    #     print(f"🔍 检测到的量子层索引: {quantum_layer_indices}")
        
    #     for name, param in model.named_parameters():
    #         should_train = False
            
    #         # 🆕 1. 量子相关参数 - 必须可训练
    #         quantum_keywords = [
    #             'quantum_ffn', 'quantum_attention', 'quantum_circuit', 'quantum_layer',
    #             'proj_in', 'proj_out', 'quantum_scale', 'scale',
    #             'weights',  # PennyLane量子参数
    #             'TorchLayer'  # PennyLane层参数
    #         ]
            
    #         # 🆕 2. LayerNorm参数 - 必须可训练（关键！）
    #         layernorm_keywords = [
    #             'layer_norm', 'layernorm', 'input_layernorm', 
    #             'post_attention_layernorm', 'final_layer_norm',
    #             'self_attn_layer_norm', 'ln_', 'norm'
    #         ]
            
    #         # 🆝 3. 检查是否是量子层中的参数
    #         is_quantum_layer_param = self._is_quantum_layer_param(name, quantum_layer_indices)
            
    #         # 🆕 4. 判断是否是量子参数
    #         is_quantum_param = any(keyword in name.lower() for keyword in quantum_keywords)
    #         is_layernorm_param = any(keyword in name.lower() for keyword in layernorm_keywords)
            
    #         # 🆕 5. 决策逻辑
    #         if is_quantum_param or is_layernorm_param:
    #             # 量子参数和LayerNorm必须训练
    #             should_train = True
    #             if is_quantum_param:
    #                 quantum_param_count += param.numel()
    #         elif is_quantum_layer_param:
    #             # 量子层中的其他参数也要训练
    #             should_train = True
    #             quantum_param_count += param.numel()
    #         elif 'embed_tokens' in name or 'embed_positions' in name:
    #             # 嵌入层冻结
    #             should_train = False
    #             classical_param_count += param.numel()
    #         elif 'lm_head' in name:
    #             # 输出层可以选择冻结或训练
    #             should_train = True  # 通常保持可训练以适应新任务
    #         else:
    #             # 🆕 经典transformer层：根据策略决定
    #             if self._is_classical_transformer_param(name, quantum_layer_indices):
    #                 should_train = False  # 冻结经典层
    #                 classical_param_count += param.numel()
    #             else:
    #                 should_train = True  # 其他参数保持可训练
            
    #         param.requires_grad = should_train
            
    #         if should_train:
    #             trainable_count += 1
    #         else:
    #             frozen_count += 1
            
    #         # 🆕 详细日志（前20个参数）
    #         if trainable_count + frozen_count <= 20:
    #             status = "✅训练" if should_train else "❄️ 冻结"
    #             self.exp_logger.info(f"  {status}: {name}")

    #     self.exp_logger.info(f"\n📊 参数冻结统计:")
    #     self.exp_logger.info(f"  - 可训练参数个数: {trainable_count}")
    #     self.exp_logger.info(f"  - 冻结参数个数: {frozen_count}")
    #     self.exp_logger.info(f"  - 量子参数数量: {quantum_param_count:,}")
    #     self.exp_logger.info(f"  - 冻结经典参数: {classical_param_count:,}")
    #     self.exp_logger.info(f"  - 可训练参数比例: {trainable_count/(trainable_count+frozen_count)*100:.1f}%")

    #     return quantum_param_count, classical_param_count
    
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

        self.exp_logger.info(f"参数冻结完成:")
        self.exp_logger.info(f"  - 可训练参数数量: {trainable_count}")
        self.exp_logger.info(f"  - 冻结参数数量: {frozen_count}")
        self.exp_logger.info(f"  - 可训练量子参数: {quantum_param_count:,}")
        self.exp_logger.info(f"  - 冻结经典参数: {classical_param_count:,}")

        return quantum_param_count, classical_param_count

    def _get_quantum_layer_indices(self, model):
        """获取量子层的索引"""
        quantum_indices = []
        
        # 根据模型类型获取层
        if hasattr(model.model, 'decoder') and hasattr(model.model.decoder, 'layers'):
            layers = model.model.decoder.layers
            layer_prefix = "model.decoder.layers"
        elif hasattr(model.model, 'layers'):
            layers = model.model.layers
            layer_prefix = "model.layers"
        else:
            return quantum_indices
        
        for i, layer in enumerate(layers):
            # 检查是否是量子层
            if hasattr(layer, 'quantize_ffn') and layer.quantize_ffn:
                quantum_indices.append(i)
            elif hasattr(layer, 'layer_type') and layer.layer_type == "moe":
                quantum_indices.append(i)
                
        return quantum_indices

    def _is_quantum_layer_param(self, param_name, quantum_layer_indices):
        """检查参数是否属于量子层"""
        for idx in quantum_layer_indices:
            # 检查参数名是否包含量子层的路径
            if f"layers.{idx}." in param_name or f"decoder.layers.{idx}." in param_name:
                return True
        return False

    def _is_classical_transformer_param(self, param_name, quantum_layer_indices):
        """检查是否是经典transformer层的参数"""
        import re
        
        # 提取层索引
        layer_match = re.search(r'layers\.(\d+)\.', param_name)
        if layer_match:
            layer_idx = int(layer_match.group(1))
            # 如果不是量子层，就是经典层
            return layer_idx not in quantum_layer_indices
        
        return False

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

        total_layers = len(layers)
        print(f"🔍 实际检测到的总层数: {total_layers}")
        
        # 🆕 动态计算一半层数作为量子FFN
        half_layers = total_layers // 2
        
        # 选择一半的层作为量子FFN（这里选择偶数索引的层）
        full_quantum_layers = [i for i in range(0, total_layers, 2)][:half_layers]
        
        # 确保不超过总层数
        full_quantum_layers = [i for i in full_quantum_layers if i < total_layers]
        
        # MoE层保持为空（如果您不想要MoE的话）
        moe_layers = []

        print(f"🔍 动态层分配策略:")
        print(f"  - 实际总层数: {total_layers}")
        print(f"  - 计划量子FFN层数: {len(full_quantum_layers)}")
        print(f"  - 完全量子FFN层: {full_quantum_layers}")
        print(f"  - 量子MoE层: {moe_layers}")

        successful_replacements = 0

        for layer_idx in range(total_layers):
            if layer_idx < len(layers):
                try:
                    original_layer = layers[layer_idx]

                    if layer_idx in full_quantum_layers:
                        print(f"🔄 正在替换第 {layer_idx} 层为量子FFN...")
                        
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

                        layers[layer_idx] = hybrid_layer
                        successful_replacements += 1
                        print(f"  ✅ 第 {layer_idx} 层替换成功")

                    elif layer_idx in moe_layers:
                        # MoE层（如果以后需要的话）
                        hybrid_layer = HybridQuantumLayer(
                            original_layer=original_layer,
                            d_model=d_model,
                            n_heads=n_heads,
                            quantize_attention=False,
                            quantize_ffn=False,
                            n_qubits_attention=4,
                            n_qubits_ffn=self.args.n_qubits,
                            q_device=self.args.q_device,
                            layer_type="moe"
                        ).to(next(model.parameters()).device)
                        
                        layers[layer_idx] = hybrid_layer
                        successful_replacements += 1
                        print(f"  ✅ 第 {layer_idx} 层替换为MoE成功")
                    else:
                        print(f"  ⏭️  第 {layer_idx} 层保持为经典层")

                except Exception as e:
                    print(f"❌ 替换第{layer_idx}层失败: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

        print(f"🎉 成功替换 {successful_replacements} 层")
        print(f"📊 替换比例: {successful_replacements}/{total_layers} = {successful_replacements/total_layers*100:.1f}%")

        # 绑定路由管理方法（即使没有MoE也保持兼容性）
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
        
        return successful_replacements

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

    def train_with_finetune_framework(self, data_path=None, train_samples=None, eval_samples=None):
        """
        使用第一段代码的微调框架来训练量子模型
        """
        print("🚀 使用微调框架训练量子模型...")
        
        # 如果提供了样本数据，转换为适合的格式
        if train_samples is not None:
            print(f"使用提供的训练样本: {len(train_samples)}")
            data = self._convert_samples_to_alpaca_format(train_samples, eval_samples)
        elif data_path:
            print(f"从路径加载数据: {data_path}")
            if data_path.endswith(".json"):
                from datasets import load_dataset
                data = load_dataset("json", data_files=data_path)
            else:
                from datasets import load_dataset
                data = load_dataset(data_path)
        else:
            raise ValueError("必须提供train_samples或data_path")
        
        # 设置tokenizer
        self.tokenizer.pad_token_id = 0  # unk token
        self.tokenizer.padding_side = "left"  # Allow batched inference
        
        # 定义tokenize函数
        def tokenize(prompt, add_eos_token=True):
            result = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.args.seq_len,
                padding=False,
                return_tensors=None,
            )
            if (
                result["input_ids"][-1] != self.tokenizer.eos_token_id
                and len(result["input_ids"]) < self.args.seq_len
                and add_eos_token
            ):
                result["input_ids"].append(self.tokenizer.eos_token_id)
                result["attention_mask"].append(1)

            result["labels"] = result["input_ids"].copy()
            
            # 🆕 关键修复：不生成position_ids，让模型自动处理
            # 移除或注释掉任何position_ids的生成
            return result

        def generate_and_tokenize_prompt(data_point):
            full_prompt = self._generate_prompt(data_point)
            tokenized_full_prompt = tokenize(full_prompt)
            
            if not getattr(self.args, 'train_on_inputs', True):
                user_prompt = self._generate_prompt({**data_point, "output": ""})
                tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
                user_prompt_len = len(tokenized_user_prompt["input_ids"])

                tokenized_full_prompt["labels"] = (
                    [-100] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
                )
            return tokenized_full_prompt

        # 准备数据
        val_set_size = getattr(self.args, 'num_dev', 100)
        if val_set_size > 0:
            if isinstance(data, dict) and "train" in data:
                # 来自文件的数据
                train_val = data["train"].train_test_split(
                    test_size=val_set_size, shuffle=True, seed=42
                )
                train_data = train_val["train"].shuffle().map(generate_and_tokenize_prompt)
                val_data = train_val["test"].shuffle().map(generate_and_tokenize_prompt)
            else:
                # 来自samples的数据
                from datasets import Dataset
                all_data = Dataset.from_list(data)
                train_val = all_data.train_test_split(
                    test_size=val_set_size, shuffle=True, seed=42
                )
                train_data = train_val["train"].shuffle().map(generate_and_tokenize_prompt)
                val_data = train_val["test"].shuffle().map(generate_and_tokenize_prompt)
        else:
            if isinstance(data, dict) and "train" in data:
                train_data = data["train"].shuffle().map(generate_and_tokenize_prompt)
            else:
                from datasets import Dataset
                train_data = Dataset.from_list(data).shuffle().map(generate_and_tokenize_prompt)
            val_data = None

        # 🔥 获取模型当前设备信息
        try:
            model_device = next(self.model.parameters()).device
            print(f"🔍 模型设备: {model_device}")
            use_cuda = "cuda" in str(model_device)
        except:
            print("⚠️ 无法确定模型设备，默认使用CPU")
            model_device = "cpu"
            use_cuda = False
        
        # 配置训练参数
        micro_batch_size = getattr(self.args, 'eval_batch_size', 2)
        batch_size = getattr(self.args, 'train_batch_size', 4)
        gradient_accumulation_steps = batch_size // micro_batch_size
        
        # 检查分布式训练
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        ddp = world_size != 1
        if ddp:
            gradient_accumulation_steps = gradient_accumulation_steps // world_size

        # 创建训练器
        training_args = transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=50,
            max_steps=self.args.max_steps,
            learning_rate=5e-5,
            fp16=use_cuda,  # 🔥 只有CUDA时才用fp16
            gradient_checkpointing=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="no",
            save_strategy="no",
            output_dir=getattr(self.args, 'output_dir', './trained_models/quantum'),
            report_to=None,
            overwrite_output_dir=True,
            dataloader_pin_memory=False,
            dataloader_num_workers=0,
            remove_unused_columns=True,
            # 🔥 关键设置
            no_cuda=not use_cuda,  # 🔥 如果模型在CPU，就禁用CUDA
            # device=model_device if use_cuda else "cpu",  # 🔥 明确指定设备
        )
        
        # print(f"🔧 训练配置: 设备={training_args.device}, no_cuda={training_args.no_cuda}")

        evaluation_callback = EvaluationCallback(self, self.exp_logger, eval_steps=500)
        # 创建训练器
        trainer = QuantumTrainer(
            quantum_framework=self,
            exp_logger=self.exp_logger,
            model=self.model,
            train_dataset=train_data,
            eval_dataset=val_data,
            args=training_args,  # 🔥 使用我们配置的参数
            data_collator=transformers.DataCollatorForSeq2Seq(
                self.tokenizer, 
                pad_to_multiple_of=8, 
                return_tensors="pt", 
                padding=True,
                max_length=64
            ),
            callbacks=[evaluation_callback]
        )
        trainer.evaluation_callback = evaluation_callback
        
        # 禁用缓存以节省内存
        self.model.config.use_cache = False

        # 🔥 手动垃圾回收
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
        # 开始训练
        self.exp_logger.info("🎯 开始微调训练...")
        try:
            trainer.train(resume_from_checkpoint=getattr(self.args, 'resume_from_checkpoint', None))
        except Exception as e:
            self.exp_logger.info(f"❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return

        # 保存模型
        output_dir = getattr(self.args, 'output_dir', './trained_models/quantum')
        try:
            trainer.save_model(output_dir)
            
            if getattr(self.args, 'save_tokenizer', True):
                self.tokenizer.save_pretrained(output_dir)
            
            self.exp_logger.info("✅ 微调训练完成！")
            self.exp_logger.info(f"💾 模型已保存到: {output_dir}")
        except Exception as e:
            self.exp_logger.info(f"❌ 保存模型时出现错误: {e}")
    
    def _convert_samples_to_alpaca_format(self, train_samples, eval_samples=None):
        """
        将你的样本格式转换为Alpaca格式
        """
        data = []
        
        for sample in train_samples:
            # 根据你的Sample结构调整
            if hasattr(sample, 'candidates') and hasattr(sample, 'correct_candidate'):
                # 分类任务格式
                instruction = getattr(sample, 'question', '') or getattr(sample, 'instruction', '')
                input_text = getattr(sample, 'context', '') or ''
                
                if isinstance(sample.correct_candidate, list):
                    output = sample.correct_candidate[0] if sample.correct_candidate else ''
                else:
                    output = sample.correct_candidate or ''
                    
            else:
                # 生成任务格式
                instruction = getattr(sample, 'instruction', '') or getattr(sample, 'question', '')
                input_text = getattr(sample, 'input', '') or getattr(sample, 'context', '')
                output = getattr(sample, 'output', '') or getattr(sample, 'answer', '')
            
            data_point = {
                "instruction": instruction,
                "input": input_text,
                "output": output
            }
            data.append(data_point)
        
        return data

    def _generate_prompt(self, data_point):
        """
        生成Alpaca风格的prompt
        """
        if data_point.get("input"):
            return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

    ### Instruction:
    {data_point["instruction"]}

    ### Input:
    {data_point["input"]}

    ### Response:
    {data_point["output"]}"""
        else:
            return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

    ### Instruction:
    {data_point["instruction"]}

    ### Response:
    {data_point["output"]}"""

def main():
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    args = parse_args()

    # 添加兼容第一段代码的参数
    if not hasattr(args, 'train_on_inputs'):
        args.train_on_inputs = True
    if not hasattr(args, 'resume_from_checkpoint'):
        args.resume_from_checkpoint = None
    if not hasattr(args, 'save_tokenizer'):
        args.save_tokenizer = True
    if not hasattr(args, 'moe_routing_loss_weight'):
        args.moe_routing_loss_weight = 0.01

    # 实验日志设置
    filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
    exp_logger = ExperimentLogger(
        base_log_dir="./logs",
        experiment_name="quantum_finetune",
        filename_without_ext=filename_without_ext
    )
    exp_logger.save_config(args)
    set_seed(args.seed)

    if hasattr(args, 'task_name') and args.task_name:
        print(f"🎯 开始在 {args.task_name} 上使用微调框架训练模型...")

        # 加载任务和数据
        task = get_task(args.task_name)
        train_sets, dev_sets, test_sets = task.sample_train_sets(
            num_train=args.num_train,
            num_dev=args.num_dev,
            num_eval=args.num_eval,
            num_train_sets=args.num_train_sets,
            seed=args.train_set_seed
        )

        framework = Framework(args, task=task, exp_logger=exp_logger)
        # framework = Framework(args, exp_logger=exp_logger)

        if args.num_train > 0:
            print(f"📚 使用微调框架训练 {args.num_train} 个样本...")
            
            train_samples = train_sets[0]
            dev_samples = dev_sets[0] if dev_sets else []
            
            # 🔥 使用新的微调训练方法
            framework.train_with_finetune_framework(
                train_samples=train_samples, 
                eval_samples=dev_samples
            )
            
            print("✅ 微调训练完成！")

            # 评估训练效果
            if dev_samples:
                print("📊 评估训练效果...")
                metrics = framework.evaluate([], dev_samples)
                print(f"验证结果: {metrics}")

        # 下游任务评估
        print("\n" + "=" * 80)
        print("🎯 开始下游任务评估...")
        
        downstream_tasks = [
            "HellaSwagTest",
            "ARCETest", 
            "ARCCTest",
        ]

        downstream_results = {}
        for i, task_name in enumerate(downstream_tasks, 1):
            print(f"\n📋 [{i}/{len(downstream_tasks)}] 评估任务: {task_name}")
            
            try:
                eval_task = get_task(task_name)
                _, _, eval_test_sets = eval_task.sample_train_sets(
                    num_train=0,
                    num_eval=100,
                    num_train_sets=1,
                    seed=args.seed
                )
                
                eval_test_samples = eval_test_sets[0]
                task_metrics = framework.evaluate([], eval_test_samples)
                downstream_results[task_name] = task_metrics
                
                main_metric = task_metrics.get('accuracy', list(task_metrics.values())[0])
                print(f"   ✅ {task_name} 结果: {main_metric:.4f}")
                
            except Exception as e:
                print(f"   ❌ {task_name} 评估失败: {e}")
                downstream_results[task_name] = {"error": str(e)}

        # 结果汇总
        print("\n" + "=" * 80)
        print("📊 微调训练结果汇总")
        print("=" * 80)

        # 🆕 添加训练过程评估结果汇总到日志
        if hasattr(framework, 'evaluation_callback') and framework.evaluation_callback:
            training_progress = framework.evaluation_callback.evaluation_results
            
            print("\n" + "=" * 80)
            print("📈 训练过程评估结果汇总")
            print("=" * 80)
            
            # 🆕 记录训练进度汇总到日志
            exp_logger.info("======== 训练过程评估结果汇总 ========")
            
            for result in training_progress:
                step = result["step"]
                avg_perf = result.get("avg_downstream_performance", 0)
                print(f"步数 {step:4d}: 平均下游性能 {avg_perf:.4f}")
                
                # 🆕 记录每步汇总到日志
                exp_logger.info(f"步数 {step:4d}: 平均下游性能 {avg_perf:.4f}")
            
            # 添加到最终结果中
            final_results["training_progress"] = training_progress

        # 🆕 最终保存所有结果到日志
        exp_logger.finalize(final_results)

        successful_results = []
        for task_name, metrics in downstream_results.items():
            if "error" not in metrics:
                main_metric = metrics.get('accuracy', list(metrics.values())[0])
                successful_results.append(main_metric)
                print(f"{task_name:20s}: {main_metric:.4f}")

        if successful_results:
            avg_accuracy = sum(successful_results) / len(successful_results)
            print(f"{'平均准确率':20s}: {avg_accuracy:.4f}")

        # 保存结果
        final_results = {
            "training_method": "finetune_framework",
            "downstream_results": downstream_results,
            "summary": {
                "average_accuracy": avg_accuracy if successful_results else 0,
                "successful_evaluations": len(successful_results)
            }
        }
        
        exp_logger.finalize(final_results)
        print(f"💾 实验结果已保存")

if __name__ == "__main__":
    main()