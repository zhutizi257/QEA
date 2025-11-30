import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional, Union, List, Dict, Tuple
import torch.nn as nn
import pennylane as qml

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import TrainerCallback, Trainer, AutoConfig, AutoTokenizer, AutoModelForCausalLM, HfArgumentParser, \
    TrainingArguments, DataCollatorForTokenClassification, TrainerState, TrainerControl
from transformers.trainer_utils import speed_metrics
from dataclasses import dataclass, field
from utils.metrics import calculate_metric
from utils.tasks import get_task
from utils.utils import logger, count_time, encode_prompt, Prediction, forward_wrap_with_option_len, \
    write_metrics_to_file, NondiffCollator, SIGUSR1Callback, DataCollatorWithPaddingAndNesting
import sys
# sys.path.append(os.path.join(os.getcwd(), "peft/src/"))
# from peft import (
#     LoraConfig,
#     BottleneckConfig,
#     PrefixTuningConfig,
#     get_peft_model,
#     get_peft_model_state_dict,
#     prepare_model_for_int8_training,
#     set_peft_model_state_dict,
# )

device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/Llama-7b"
n_b = 2
q = "default.qubit"
diff = "backprop"
# q = "lightning.gpu"
# diff = "adjoint"


from utils.experiment_logger import ExperimentLogger

filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]

exp_logger = ExperimentLogger(
    base_log_dir="/home/zhangchenhao/project/dfq-quanta/run/logs",
    experiment_name="",
    filename_without_ext=filename_without_ext
)

exp_logger.info(filename_without_ext)

class SoftToHardRouter(nn.Module):
    def __init__(self, d_model, total_training_steps=200000):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)
        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 🆕 新的三阶段策略
        self.force_classical_steps = 0  # 0-1万步：强制经典
        self.force_quantum_steps = 5000  # 1万-2万步：强制量子
        self.free_competition_start = 5000  # 2万步后：自由竞争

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
        # 让 gate 的权重 dtype 和输入一致
        if self.gate.weight.dtype != x.dtype:
            logits = F.linear(x, self.gate.weight.to(x.dtype), self.gate.bias.to(x.dtype))
        else:
            logits = self.gate(x)

        phase, temperature, should_use_hard = self.get_current_phase_and_temperature()

        batch_size, seq_len, _ = x.shape

        if phase == "force_classical":
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device, dtype=x.dtype)  # 👈 加 dtype
            routing_weights[:, :, 0] = 1.0
            phase_info = "forced_classical"
        elif phase == "force_quantum":
            routing_weights = torch.zeros(batch_size, seq_len, 2, device=x.device, dtype=x.dtype)  # 👈 加 dtype
            routing_weights[:, :, 1] = 1.0
            phase_info = "forced_quantum"
        else:
            if should_use_hard:
                routing_weights = F.one_hot(torch.argmax(logits, dim=-1), num_classes=2).to(dtype=x.dtype)
                phase_info = f"free_{phase.replace('free_', '')}_hard"
            else:
                routing_weights = F.softmax(logits.to(torch.float32) / float(temperature), dim=-1).to(dtype=x.dtype)
                phase_info = f"free_{phase.replace('free_', '')}_soft"

        routing_loss = self.calculate_enhanced_routing_loss(routing_weights.to(torch.float32),
                                                            logits.to(torch.float32), phase)
        return routing_weights, routing_loss, phase_info, temperature


    def get_detailed_routing_stats(self, x):
        with torch.no_grad():
            # logits = self.gate(x)
            if self.gate.weight.dtype != x.dtype:
                logits = F.linear(x, self.gate.weight.to(x.dtype), self.gate.bias.to(x.dtype))
            else:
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
            classical_weight = routing_weights[:, :, 0:1].to(classical_output.dtype)
            quantum_weight   = routing_weights[:, :, 1:2].to(quantum_output.dtype)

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

        self.scale = nn.Parameter(torch.ones(1))

        qnode = create_qnode(q_device, n_qubits, n_layers)
        weight_shapes = {"weights": (n_layers, n_qubits, 6)}
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

        self._initialize_weights()

    def set_projection_dtype(self, proj_dtype: torch.dtype):
        self.proj_in.to(dtype=proj_dtype)
        self.proj_out.to(dtype=proj_dtype)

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

        # x 与主干保持相同 dtype（通常是 bfloat16）
        residual_flat = x.view(-1, self.d_model)

        # 进入量子前，用 bfloat16 做投影
        x_proj = self.proj_in(x)                       # bfloat16
        flat   = x_proj.view(-1, x_proj.size(-1))      # bfloat16

        # 量子电路内部统一用 float32
        flat_fp32 = flat.to(torch.float32)
        q_out_fp32 = self.quantum_layer(flat_fp32)     # float32

        if torch.is_complex(q_out_fp32):
            q_out_fp32 = q_out_fp32.real

        # 出电路后立刻 cast 回投影层的 dtype（与模型一致，bfloat16）
        q_out = q_out_fp32.to(x_proj.dtype)            # bfloat16

        out = self.proj_out(q_out)                     # bfloat16

        out = residual_flat + self.scale.to(out.dtype) * out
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
                    
                    input_tensor_fp32 = input_tensor.to(torch.float32)
                    quantum_enhanced  = self.quantum_processor(input_tensor_fp32)  # float32

                    if torch.is_complex(quantum_enhanced):
                        quantum_enhanced = quantum_enhanced.real
                    quantum_enhanced = quantum_enhanced.to(quantum_input.dtype)
                    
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
                hidden_states = residual + self.attn_scale.to(residual.dtype) * attn_output
                attn_weights = None
                present_key_value = None
            except Exception as e:
                print(f"局部量子注意力错误: {e}")
                # 创建fallback注意力
                if not hasattr(self, '_fallback_attention'):
                    self._fallback_attention = nn.MultiheadAttention(
                        self.d_model, self.n_heads, batch_first=True
                    ).to(device=hidden_states.device, dtype=hidden_states.dtype)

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
                hidden_states = residual + self.ffn_scale.to(residual.dtype) * ffn_output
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

@dataclass
class OurArguments(TrainingArguments):
    # ========= 基本任务配置 =========
    task_name: str = "COMMONSENSE170K"  # 对应 TASK
    model_name: str = "/home/zhangchenhao/project/pretrained_model/Llama-7b"  # 对应 MODEL
    
    # ========= 训练配置 =========
    num_train_epochs: int = 3  # 对应 EPOCH
    per_device_train_batch_size: int = 1  # 对应 BS  
    per_device_eval_batch_size: int = 1  # 对应 BS
    learning_rate: float = 1e-4  # 对应 LR
    seed: int = 314159  # 对应 SEED
    train_set_seed: int = 2718281  # 对应 TRAIN_SET_SEED
    
    # ========= 数据配置 =========
    num_train: int = 6000  # 对应 TRAIN
    num_dev: int = 200     # 对应 DEV
    num_eval: int = 200   # 对应 EVAL
    
    # ========= 训练策略配置 =========
    tuning_type: str = "quanta_quantum"  # 对应 MODE/TYPE
    trainer: str = "regular"  # 对应 TRAINER
    
    # ========= COMMONSENSE170K 任务特定配置 =========
    gradient_accumulation_steps: int = 1  # GA = BS / 1，这里设为2
    train_as_classification: bool = True  # COMMONSENSE170K任务特定
    
    # ========= 评估和保存配置 =========
    logging_steps: int = 200
    evaluation_strategy: str = "steps"
    eval_steps: int = 200  # 注意：bash中是eval_step，这里改为eval_steps
    save_strategy: str = "steps" 
    save_steps: int = 2000  # 注意：bash中是save_step，这里改为save_steps
    save_total_limit: int = 1
    load_best_model_at_end: bool = True
    
    # ========= 输出配置 =========
    output_dir: str = "/home/zhangchenhao/project/dfq-quanta/run/result/dfq1"
    overwrite_output_dir: bool = True
    tag: str = "quanta_quantum-3-2-1e-4-314159"  # 对应 TAG=$MODE-$EPOCH-$BS-$LR-$SEED
    
    # ========= PEFT/QuanTA配置 ========= 
    target_modules: List[str] = field(default_factory=lambda: ['q_proj', 'v_proj'])
    quanta_per_dim_features: Tuple[int, ...] = (16, 8, 8, 4)
    
    # ========= 量子相关参数（保持原有） =========
    enable_quantum: bool = True
    quantum_qubits: int = 4
    quantum_layers: int = 2  
    quantum_weight: float = 0.1
    
    # ========= 其他原有参数（保持不变） =========
    wandb_project: str = "test"
    num_train_sets: int = None
    result_file: str = None
    weight_decay: float = 0.0
    
    # Model loading
    load_float16: bool = False  
    load_bfloat16: bool = True  
    load_int8: bool = False  
    max_length: int = 2048  
    
    # Training
    only_train_option: bool = True
    
    # QuanTA 参数
    quanta_d: int = 4
    quanta_per_dim_features2: Tuple[int] = None
    quanta_sum_mode: bool = False
    quanta_initialize_mode: str = 'sum_opposite_freeze_one'
    quanta_dropout: float = 0.0
    
    # Generation
    sampling: bool = False  
    temperature: float = 1.0  
    num_beams: int = 1  
    top_k: int = None  
    top_p: float = 0.95  
    max_new_tokens: int = 50  
    eos_token: str = "\n"  
    
    # Saving
    save_model: bool = False
    no_eval: bool = False
    
    # Linear probing
    linear_probing: bool = False
    lp_early_stopping: bool = False
    
    # Display
    verbose: bool = False
    
    # Non-diff objective
    non_diff: bool = False
    
    # Auto saving when interrupted
    save_on_interrupt: bool = False
    
    # 量子相关参数（原有的，保持不变）
    use_quantum: bool = True
    quantum_ffn_layers: List[int] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])
    quantum_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    n_qubits: int = 8
    q_device: str = q
    freeze_classical: bool = True
    quantum_ffn_strategy: str = "full"
    train_quantum_projections: bool = True
    
    use_quantum_attention: bool = True
    n_qubits_attention: int = 4  
    attention_quantum_layers: int = 2  
    
    # 局部量子注意力参数
    local_attention_window_size: int = 16  
    local_attention_qubits: int = 4  
    quantum_attention_scale: float = 0.1  
    
    # MoE
    use_quantum_moe: bool = True
    moe_transition_steps: int = 80000
    moe_routing_loss_weight: float = 0.01
    
    max_steps: int = 200000
    train_batch_size: int = n_b
    eval_batch_size: int = n_b
    seq_len: int = 128
    
    # ========= 🆕 根据不同任务调整的配置函数 =========
    def __post_init__(self):
        super().__post_init__()
        
        # 🎯 根据任务类型自动调整配置
        if self.task_name == "COMMONSENSE170K":
            # COMMONSENSE170K 任务配置
            self.gradient_accumulation_steps = max(1, self.per_device_train_batch_size // 1)
            self.per_device_train_batch_size = 1  # 强制设为1
            self.per_device_eval_batch_size = 1
            self.train_as_classification = True
            
        elif self.task_name == "DROP":
            # DROP 任务配置
            self.gradient_accumulation_steps = max(1, self.per_device_train_batch_size // 1) 
            self.per_device_train_batch_size = 1
            self.per_device_eval_batch_size = 1
            self.train_as_classification = False
            
        elif self.task_name == "MATH10K":
            # MATH10K 任务配置
            self.gradient_accumulation_steps = max(1, self.per_device_train_batch_size // 1)
            self.per_device_train_batch_size = 1
            self.per_device_eval_batch_size = 1
            self.train_as_classification = False
        
        # 🏷️ 自动生成tag
        if not hasattr(self, '_tag_set'):
            self.tag = f"{self.tuning_type}-{self.num_train_epochs}-{self.per_device_train_batch_size}-{self.learning_rate}-{self.seed}"
            self._tag_set = True
        
        # 📊 打印当前配置摘要
        print(f"🎯 任务配置摘要:")
        print(f"  - 任务: {self.task_name}")
        print(f"  - 模型: {self.model_name.split('/')[-1]}")
        print(f"  - 训练样本: {self.num_train}, 验证: {self.num_dev}, 测试: {self.num_eval}")
        print(f"  - 批次大小: {self.per_device_train_batch_size}, 梯度累积: {self.gradient_accumulation_steps}")
        print(f"  - 学习率: {self.learning_rate}, 训练轮次: {self.num_train_epochs}")
        print(f"  - 分类训练: {self.train_as_classification}")
        print(f"  - 评估频率: 每{self.eval_steps}步")
        print(f"  - 输出目录: {self.output_dir}")


def parse_args():
    parser = HfArgumentParser(OurArguments)
    args = parser.parse_args_into_dataclasses()[0]
    return args


def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters()) / 1000 / 1000
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad) / 1000 / 1000
    exp_logger.info({"Total(M)": total_num, "Trainable(M)": trainable_num})
    return {'Total(M)': total_num, 'Total Trainable(M)': trainable_num}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


class Framework:

    def __init__(self, args, task):
        self.args = args
        self.task = task
        self.model, self.tokenizer = self.load_model()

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
            torch_dtype = torch.bfloat16
            # if self.args.load_float16:
            #     torch_dtype = torch.float16
            # elif self.args.load_bfloat16:
            #     torch_dtype = torch.bfloat16
            # model = AutoModelForCausalLM.from_pretrained(
            #     self.args.model_name,
            #     config=config,
            #     torch_dtype=torch.float32,  # 强制float32
            # )
            
            model = AutoModelForCausalLM.from_pretrained(self.args.model_name, config=config, device_map='auto',
                                                         torch_dtype=torch_dtype, )

            # 移到CPU
            # device = torch.device(device111)
            # model = model.to(device)
            model.eval()

        model_device = next(model.parameters()).device
        model_dtype  = next(model.parameters()).dtype
        self.model_device = model_device
        self.model_dtype  = model_dtype

        self.replace_with_hybrid_quantum_moe_layers(model, model_device, model_dtype)

        self.freeze_classical_parameters(model)

        return model, tokenizer

    
    def replace_with_hybrid_quantum_moe_layers(self, model, model_device, model_dtype):
        def _set_module_dtype_(module: nn.Module, dtype: torch.dtype):
            # 只把 Linear / LayerNorm / MultiheadAttention 的参数切 dtype
            for name, sub in module.named_modules():
                if isinstance(sub, (nn.Linear, nn.LayerNorm, nn.MultiheadAttention)):
                    try:
                        sub.to(dtype=dtype)
                    except Exception:
                        pass

        def _set_router_dtype_(module: nn.Module, dtype: torch.dtype):
            # Router 的 gate 必须和主干 dtype 一致
            if hasattr(module, 'router') and hasattr(module.router, 'gate'):
                module.router.gate.to(dtype=dtype)
        
        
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
                        ).to(model_device)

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
                        ).to(model_device)
                    else:
                        continue
                    
                    # 取“原始层”的设备与精度
                    try:
                        orig_param = next(p for p in original_layer.parameters() if p is not None)
                        orig_device = orig_param.device
                        orig_dtype  = orig_param.dtype
                    except StopIteration:
                        # 极少数情况下原层可能无参数（比如纯容器层），fallback 到全局
                        orig_device = model_device
                        orig_dtype  = model_dtype

                    # 让新层放到**同一张卡、同一 dtype**
                    hybrid_layer = hybrid_layer.to(device=orig_device, dtype=orig_dtype)

                    # 再次确保内部新建 Linear/LayerNorm/MHA 同 dtype
                    _set_module_dtype_(hybrid_layer, orig_dtype)

                    # 如果是 QuantumFFN，线性投影也切 dtype
                    if hasattr(hybrid_layer, 'ffn') and isinstance(hybrid_layer.ffn, QuantumFFN):
                        hybrid_layer.ffn.set_projection_dtype(orig_dtype)

                    # 如果是量子MoE，把 router 的 gate 也切 dtype
                    if hasattr(hybrid_layer, 'ffn') and isinstance(hybrid_layer.ffn, QuantumMoEFFN):
                        _set_router_dtype_(hybrid_layer.ffn, orig_dtype)

                    # 最后替换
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

    def forward(self, input_ids, option_len=None, generation=False):
        input_ids = torch.tensor([input_ids]).to(self.model.device)

        if generation:
            args = self.args
            outputs = self.model.generate(input_ids=input_ids, do_sample=args.sampling, temperature=args.temperature,
                                          num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k,
                                          max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)),
                                          num_return_sequences=1, eos_token_id=[
                    self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id], )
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

    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        verbose = verbose or self.args.verbose
        if verbose:
            exp_logger.info("========= Example =========")
            exp_logger.info(f"Candidate: {eval_sample.candidates}")
            exp_logger.info(f"Correct candidate: {eval_sample.correct_candidate}")

        encoded_candidates, option_lens = encode_prompt(self.task, self.task.get_template(), train_samples, eval_sample,
                                                        self.tokenizer, max_length=self.args.max_length,
                                                        generation=self.task.generation,
                                                        max_new_tokens=self.args.max_new_tokens)

        outputs = []
        if self.task.generation:
            # exp_logger.info('是生成任务')
            # For generation tasks, return the autoregressively-generated text
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                exp_logger.info("=== Prompt ===")
                exp_logger.info(self.tokenizer.decode(encoded_candidates[0]))
                exp_logger.info(f"Output: {output_text}")
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # exp_logger.info('不是生成任务')
            # For classification/multiple-choice, calculate the probabilities of all candidates
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    if candidate_id == 0:
                        exp_logger.info("=== Candidate %d ===" % candidate_id)
                        exp_logger.info(self.tokenizer.decode(encoded_candidate))
                    else:
                        exp_logger.info("=== Candidate %d (without context)===" % candidate_id)
                        exp_logger.info(self.tokenizer.decode(encoded_candidate).split(self.task.train_sep)[-1])
                    exp_logger.info(f"Log probabilities of the option tokens: {selected_log_probs}")

                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": None})

            # (Default) length-normalized log probabilities
            # log p(candidate | input) = log p_lm(candidate | input) / |candidate #tokens|
            scores = [x['log_probs'].mean().item() for x in outputs]

            if verbose:
                exp_logger.info(f"Prediction scores: {scores}")

            if isinstance(eval_sample.correct_candidate, list):
                # For some datasets there are multiple correct answers
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))

    def evaluate(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """
        Evaluate function. If one_train_set_per_eval_sample is True, then each eval sample has its own training (demonstration) set.
        """
        self.model.eval()  # may not be necessary
        with torch.no_grad():
            if one_train_set_per_eval_sample:
                logger.info(f"There are {len(eval_samples)} validation samples and one train set per eval sample")
            else:
                logger.info(
                    f"There are {len(train_samples)} training samples and {len(eval_samples)} validation samples")
            # Prediction loop
            predictions = []
            for eval_id, eval_sample in enumerate(tqdm(eval_samples)):
                predictions.append(
                    self.one_step_pred(train_samples[eval_id] if one_train_set_per_eval_sample else train_samples,
                                       eval_sample, verbose=(eval_id < 3)))

            # Calculate metrics 
            metric_name = getattr(self.task, "metric_name", "accuracy")
            metrics = {metric_name: calculate_metric(predictions, metric_name)}
        self.model.train()  # may not be necessary
        return metrics

    def train(self, train_samples, eval_samples):
        """
        Training function
        """
        # Set tokenizer to left padding (so that all the options are right aligned)
        self.tokenizer.padding_side = "left"

        class HFDataset(Dataset):

            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]

        def _convert(samples):
            """
            Convert samples to HF-compatible dataset
            """
            data = []
            for sample in samples:
                encoded_candidates, option_lens = encode_prompt(self.task, self.task.get_template(), [], sample,
                                                                self.tokenizer, max_length=self.args.max_length,
                                                                generation=self.task.generation,
                                                                generation_with_gold=True,
                                                                max_new_tokens=self.args.max_new_tokens)
                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)

                if self.args.non_diff:
                    encoded_candidates[correct_candidate_id] = encoded_candidates[correct_candidate_id][
                                                               :-option_lens[correct_candidate_id]]

                if self.args.train_as_classification:
                    data.append([{"input_ids": encoded_candidates[_i], "labels": correct_candidate_id,
                                  "option_len": option_lens[_i], "num_options": len(sample.candidates)} for _i in
                                 range(len(encoded_candidates))])
                elif self.args.only_train_option:
                    if self.args.non_diff:
                        data.append({"input_ids": encoded_candidates[correct_candidate_id],
                                     "labels": encoded_candidates[correct_candidate_id],
                                     "option_len": option_lens[correct_candidate_id], "gold": sample.correct_candidate})
                    else:
                        data.append({"input_ids": encoded_candidates[correct_candidate_id],
                                     "labels": encoded_candidates[correct_candidate_id],
                                     "option_len": option_lens[correct_candidate_id]})
                else:
                    data.append({"input_ids": encoded_candidates[correct_candidate_id],
                                 "labels": encoded_candidates[correct_candidate_id]})
                if getattr(self.task, "metric_name", "accuracy") == "math":
                    data[-1]["input_ids"] = data[-1]["input_ids"]
            return data

        with count_time("Tokenizing training samples"):
            train_dataset = HFDataset(_convert(train_samples))
            eval_dataset = HFDataset(_convert(eval_samples))

        if self.args.only_train_option and not self.args.non_diff:
            self.model.original_forward = self.model.forward
            self.model.forward = forward_wrap_with_option_len.__get__(self.model, type(self.model))

        if self.args.non_diff:
            collator = NondiffCollator
        else:
            collator = DataCollatorForTokenClassification

        class ModelInfoCallback(TrainerCallback):
            def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
                logger.info(
                    f"New model checkpoint saved: {state.global_step}, best model checkpoint: {state.best_model_checkpoint}")

            def on_train_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
                if args.load_best_model_at_end:
                    logger.info(f"Best model loaded at end of training: {state.best_model_checkpoint}")

            def on_log(self, args, state: TrainerState, control: TrainerControl, model=None, logs=None, **kwargs):
                """🆕 添加详细日志记录"""
                if logs:
                    # 训练损失记录
                    if "loss" in logs:
                        log_data = {
                            "step": state.global_step,
                            "epoch": round(state.epoch, 3),
                            "training_loss": round(logs["loss"], 6),
                            "learning_rate": logs.get("learning_rate", 0)
                        }
                        exp_logger.info(log_data)
                    
                    # 评估结果记录
                    eval_metrics = {k: v for k, v in logs.items() if k.startswith("eval_")}
                    if eval_metrics:
                        eval_data = {
                            "step": state.global_step,
                            "epoch": round(state.epoch, 3),
                            "evaluation": {k.replace("eval_", ""): round(v, 4) if isinstance(v, float) else v 
                                        for k, v in eval_metrics.items()}
                        }
                        exp_logger.info(eval_data)
                        
                        # 在控制台也打印关键指标
                        if "eval_accuracy" in eval_metrics:
                            print(f"🎯 [Step {state.global_step}] Accuracy: {eval_metrics['eval_accuracy']:.4f}")

        class MyTrainer(Trainer):

            def evaluate(self_trainer, eval_dataset: Optional[Union[Dataset, Dict[str, Dataset]]] = None,
                         ignore_keys: Optional[List[str]] = None, metric_key_prefix: str = "eval", ) -> Dict[
                str, float]:
                ### NOTE: self is different from self_trainer!!! ###
                self.model.eval()  # may not be necessary
                with torch.no_grad():
                    # handle multipe eval datasets
                    eval_dataset = eval_dataset if eval_dataset is not None else self_trainer.eval_dataset
                    if isinstance(eval_dataset, dict):
                        metrics = {}
                        for eval_dataset_name, _eval_dataset in eval_dataset.items():
                            dataset_metrics = self_trainer.evaluate(eval_dataset=_eval_dataset, ignore_keys=ignore_keys,
                                                                    metric_key_prefix=f"{metric_key_prefix}_{eval_dataset_name}", )
                            metrics.update(dataset_metrics)
                        return metrics

                    # memory metrics - must set up as early as possible
                    self_trainer._memory_tracker.start()

                    eval_dataloader = self_trainer.get_eval_dataloader(eval_dataset)

                    start_time = time.time()

                    eval_loop = self_trainer.prediction_loop if self_trainer.args.use_legacy_prediction_loop else self_trainer.evaluation_loop
                    output = eval_loop(eval_dataloader, description="Evaluation",
                                       # No point gathering the predictions if there are no metrics, otherwise we defer to
                                       # self_trainer.args.prediction_loss_only
                                       prediction_loss_only=True if self_trainer.compute_metrics is None else None,
                                       ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix, )

                    total_batch_size = self_trainer.args.eval_batch_size * self_trainer.args.world_size
                    if f"{metric_key_prefix}_jit_compilation_time" in output.metrics:
                        start_time += output.metrics[f"{metric_key_prefix}_jit_compilation_time"]
                    output.metrics.update(speed_metrics(metric_key_prefix, start_time, num_samples=output.num_samples,
                                                        num_steps=math.ceil(output.num_samples / total_batch_size), ))

                    dev_metrics = self.evaluate([], eval_samples)

                    # Update result dictionary with custom metrics
                    for m in dev_metrics:
                        output.metrics[metric_key_prefix + '_' + m] = dev_metrics[m]

                    self_trainer.log(output.metrics)

                    self_trainer.control = self_trainer.callback_handler.on_evaluate(self_trainer.args,
                                                                                     self_trainer.state,
                                                                                     self_trainer.control,
                                                                                     output.metrics)

                    self_trainer._memory_tracker.stop_and_update_metrics(output.metrics)

                self.model.train()  # may not be necessary
                return output.metrics

        self.args.metric_for_best_model = 'eval_' + getattr(self.task, "metric_name", "accuracy")
        self.args.greater_is_better = True

        trainer = MyTrainer(model=self.model, args=self.args, train_dataset=train_dataset, eval_dataset=eval_dataset,
                            tokenizer=self.tokenizer, data_collator=DataCollatorWithPaddingAndNesting(self.tokenizer,
                                                                                                      pad_to_multiple_of=8) if self.args.train_as_classification else collator(
                self.tokenizer, pad_to_multiple_of=8), )
        trainer.add_callback(ModelInfoCallback())

        if self.args.save_on_interrupt:
            trainer.add_callback(SIGUSR1Callback())

        # Resume training from a last checkpoint
        last_checkpoint = None
        from transformers.trainer_utils import get_last_checkpoint
        if os.path.isdir(self.args.output_dir) and not self.args.overwrite_output_dir:
            last_checkpoint = get_last_checkpoint(self.args.output_dir)
        if last_checkpoint is not None and self.args.resume_from_checkpoint is None:
            exp_logger.info(f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                        "the `--output_dir` or add `--overwrite_output_dir` to train from scratch.")
        if self.args.resume_from_checkpoint is not None:
            last_checkpoint = self.args.resume_from_checkpoint

        trainer.train(resume_from_checkpoint=last_checkpoint)

        # Explicitly save the model
        if self.args.save_model:
            exp_logger.info("Save model..")
            trainer.save_model()

        # FSDP compatibility
        self.model = trainer.model

        # Reset the forward function for evaluation
        if self.args.only_train_option and not self.args.non_diff:
            if type(self.model) == FSDP:
                exp_logger.info("This is an FSDP model now. Be careful when assigning back the original forward function")
                self.model._fsdp_wrapped_module.forward = self.model._fsdp_wrapped_module.original_forward
            else:
                self.model.forward = self.model.original_forward

    def freeze_classical_parameters(self, model):
        quantum_param_count = 0
        classical_param_count = 0
        frozen_count = 0
        trainable_count = 0

        for name, param in model.named_parameters():
            should_train = False

            # 🎯 只有这两类参数可训练
            trainable_keywords = [
                'quantum_expert',  # 量子专家参数
                'router'           # 路由器参数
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

def result_file_tag(args):
    save_model_name = args.model_name.split("/")[-1]
    sample_eval_tag = "-sampleeval%d" % args.num_eval if args.num_eval is not None else ""
    sample_train_tag = "-ntrain%d" % args.num_train if args.num_train > 0 else ""
    sample_dev_tag = "-ndev%d" % args.num_dev if args.num_dev is not None else ""
    customized_tag = f"-{args.tag}" if len(args.tag) > 0 else ""
    return f"{args.task_name}-{save_model_name}" + sample_eval_tag + sample_train_tag + sample_dev_tag + customized_tag


def main():
    args = parse_args()
    args.save_safetensors = False
    set_seed(args.seed)

    exp_logger.save_config(args)

    task = get_task(args.task_name)
    train_sets, dev_sets, test_sets = task.sample_train_sets(num_train=args.num_train, num_dev=args.num_dev,
                                                             num_eval=args.num_eval, num_train_sets=args.num_train_sets,
                                                             seed=args.train_set_seed)

    framework = Framework(args, task)
    if args.train_set_seed is not None or args.num_train_sets is not None:

        train_set_seed = args.train_set_seed
        
        exp_logger.info('train_sets')
        exp_logger.info(len(train_sets))

        exp_logger.info('dev_sets')
        exp_logger.info(len(dev_sets))

        exp_logger.info('test_sets')
        exp_logger.info(len(test_sets))
        
        exp_logger.info('train_sets')
        exp_logger.info(len(train_sets[0]))

        exp_logger.info('dev_sets')
        exp_logger.info(len(dev_sets[0]))

        exp_logger.info('test_sets')
        exp_logger.info(len(test_sets[0]))
        
        train_samples = train_sets[0]
        dev_samples = dev_sets[0]
        test_samples = test_sets[0]

        # Training
        framework.train(train_samples, dev_samples)

        # if not args.no_eval:
        metrics = framework.evaluate([], test_samples)  # No in-context learning if there is training
        if dev_samples is not None:
            dev_metrics = framework.evaluate([], dev_samples)
            for m in dev_metrics:
                metrics["dev_" + m] = dev_metrics[m]

        if not args.no_eval:
            exp_logger.info("===== Train set %d =====" % train_set_seed)
            exp_logger.info(metrics)
            if args.local_rank <= 0:
                write_metrics_to_file(metrics, "/home/zhangchenhao/project/quanta/result/" + result_file_tag(
                    args) + ".json" if args.result_file is None else args.result_file)
                exp_logger.info(metrics)


if __name__ == "__main__":
    main()
