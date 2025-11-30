import math
import random
import sys
from typing import Optional, Union, List, Dict, Tuple
import json
import numpy as np
import torch.nn.functional as F
import transformers

from datasets import load_dataset
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import TrainerCallback, Trainer, AutoConfig, AutoTokenizer, AutoModelForCausalLM, HfArgumentParser, \
    TrainingArguments, DataCollatorForTokenClassification, TrainerState, TrainerControl, GPT2Tokenizer

from utils.experiment_logger import ExperimentLogger
from utils.utils import logger, count_time, encode_prompt, Prediction, forward_wrap_with_option_len, \
    write_metrics_to_file, NondiffCollator, SIGUSR1Callback, DataCollatorWithPaddingAndNesting
from utils.tasks import get_task  # 🆕 导入任务系统
from utils.metrics import calculate_metric  # 🆕 导入评估指标
from dataclasses import dataclass, field
import pennylane as qml
import torch
import torch.nn as nn
import logging
import os
from transformers import get_cosine_schedule_with_warmup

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

# 全局配置
device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/Llama-7b"
n_b = 1
q = "default.qubit"
diff = "backprop"
val_sample_ratio = 0.05

# 🆕 扩展参数配置以支持常识推理任务
@dataclass
class OurArguments(TrainingArguments):
    # ========= 任务配置 =========
    task_name: str = "COMMONSENSE170K"  # 🆕 任务名称
    mode: str = "commonsense"  # 🆕 新增模式：'wikitext' 或 'commonsense'
    
    # ========= 评估配置 =========  🆕
    evaluation_strategy: str = "steps"  # 按步数评估
    eval_steps: int = 100              # 每100步评估一次
    save_strategy: str = "steps"       # 按步数保存
    save_steps: int = 1000            # 每1000步保存一次
    logging_steps: int = 100          # 每100步记录日志
    
    # ========= 路径配置 =========
    model_name: str = name
    wikitext_path: str = "/home/zhangchenhao/project/dataset/wikitext-103-raw-v1"
    
    # ========= 数据规模配置 =========
    num_train: int = 8000  # 🆕 训练样本数
    num_dev: int = 200     # 🆕 验证样本数  
    num_eval: int = 200    # 🆕 测试样本数
    train_set_seed: int = 42
    
    # ========= 训练配置 =========
    max_steps: int = 2000
    train_batch_size: int = n_b
    eval_batch_size: int = n_b
    learning_rate: float = 7e-4
    seq_len: int = 128
    max_length: int = 128
    
    # ========= 常识推理特定配置 =========
    train_as_classification: bool = True  # 🆕 分类式训练
    only_train_option: bool = True       # 🆕 只训练正确选项
    
    # ========= 量子MoE配置 =========
    use_quantum: bool = True
    use_quantum_moe: bool = True
    quantum_ffn_layers: List[int] = field(default_factory=lambda: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30])
    quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])
    n_qubits: int = 8
    q_device: str = q
    freeze_classical: bool = True
    
    # ========= 其他配置 =========
    overwrite_output_dir: bool = True
    output_dir: str = './trained_models/quantum_moe_commonsense'
    seed: int = 42
    load_bfloat16: bool = True
    grad_ckpt: bool = False

class Framework:
    def __init__(self, args, task=None, exp_logger=None):
        self.args = args
        self.task = task  # 🆕 任务对象
        self.exp_logger = exp_logger or logging.getLogger()
        self.model, self.tokenizer = self.load_model()

    def load_model(self):
        """加载模型和分词器（保持原有逻辑）"""
        print("加载分词器")
        if 'llama' in self.args.model_name.lower():
            from transformers import LlamaTokenizer
            tokenizer = LlamaTokenizer.from_pretrained(self.args.model_name)
        elif 'opt' in self.args.model_name.lower():
            from transformers import GPT2Tokenizer
            tokenizer = GPT2Tokenizer.from_pretrained(self.args.model_name)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, use_fast=False)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print("加载模型")
        with count_time("Loading model"):
            config = AutoConfig.from_pretrained(self.args.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.args.model_name,
                config=config,
                torch_dtype=torch.float32,
            )
            model = model.to(torch.device(device111))
            model.eval()

        # 🔧 应用量子MoE改造
        if self.args.use_quantum:
            if hasattr(self.args, 'use_quantum_moe') and self.args.use_quantum_moe:
                print("开始量子MoE改造...")
                self.replace_with_hybrid_quantum_moe_layers(model)

            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        return model, tokenizer

    # 🆕 添加常识推理的前向传播函数
    def forward(self, input_ids, option_len=None, generation=False):
        """处理单个样本的前向传播"""
        input_ids = torch.tensor([input_ids]).to(self.model.device)

        if generation:
            # 生成模式（用于生成任务）
            args = self.args
            outputs = self.model.generate(
                input_ids=input_ids, 
                do_sample=False, 
                temperature=1.0,
                num_beams=1, 
                top_p=0.95, 
                top_k=None,
                max_new_tokens=min(50, args.max_length - input_ids.size(1)),
                num_return_sequences=1, 
                eos_token_id=[self.tokenizer.eos_token_id]
            )
            output_text = self.tokenizer.decode(outputs[0][input_ids.size(1):], skip_special_tokens=True).strip()
            return output_text
        else:
            # 分类模式（用于常识推理）
            with torch.inference_mode():
                self.model.eval()
                # 🔧 确保前向传播兼容量子MoE
                try:
                    batch_size, seq_len = input_ids.shape
                    position_ids = torch.arange(
                        0, seq_len, dtype=torch.long, device=input_ids.device
                    ).unsqueeze(0).expand(batch_size, -1)
                    
                    outputs = self.model(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        use_cache=False
                    )
                    logits = outputs.logits
                except Exception as e:
                    print(f"前向传播错误，使用简化模式: {e}")
                    logits = self.model(input_ids=input_ids).logits

            labels = input_ids[0, 1:]
            logits = logits[0, :-1]
            log_probs = F.log_softmax(logits, dim=-1)

            selected_log_probs = log_probs[torch.arange(len(labels)).to(labels.device), labels]
            selected_log_probs = selected_log_probs.cpu().detach()
            return selected_log_probs[-option_len:]

    # 🆕 添加单样本预测函数
    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        """单样本预测（适配常识推理任务）"""
        verbose = verbose or getattr(self.args, 'verbose', False)
        if verbose:
            print("========= Example =========")
            print(f"Candidate: {eval_sample.candidates}")
            print(f"Correct candidate: {eval_sample.correct_candidate}")

        # 编码所有候选答案
        encoded_candidates, option_lens = encode_prompt(
            self.task, self.task.get_template(), train_samples, eval_sample,
            self.tokenizer, max_length=self.args.max_length,
            generation=self.task.generation,
            max_new_tokens=50
        )

        outputs = []
        if self.task.generation:
            # 生成任务
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                print("=== Prompt ===")
                print(self.tokenizer.decode(encoded_candidates[0]))
                print(f"Output: {output_text}")
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # 分类任务：计算每个候选答案的概率
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    if candidate_id == 0:
                        print("=== Candidate %d ===" % candidate_id)
                        print(self.tokenizer.decode(encoded_candidate))
                    else:
                        print("=== Candidate %d (without context)===" % candidate_id)
                        print(self.tokenizer.decode(encoded_candidate).split(self.task.train_sep)[-1])
                    print(f"Log probabilities of the option tokens: {selected_log_probs}")

                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": None})

            # 长度标准化的对数概率
            scores = [x['log_probs'].mean().item() for x in outputs]

            if verbose:
                print(f"Prediction scores: {scores}")

            if isinstance(eval_sample.correct_candidate, list):
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))

    # 🆕 添加常识推理评估函数
    def evaluate_commonsense(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """评估常识推理任务"""
        self.model.eval()
        with torch.no_grad():
            if one_train_set_per_eval_sample:
                logger.info(f"There are {len(eval_samples)} validation samples and one train set per eval sample")
            else:
                logger.info(f"There are {len(train_samples)} training samples and {len(eval_samples)} validation samples")
            
            # 预测循环
            predictions = []
            for eval_id, eval_sample in enumerate(tqdm(eval_samples, desc="评估常识推理")):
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

    # 🆕 添加常识推理训练函数
    def train_commonsense(self, train_samples, eval_samples):
        """训练常识推理任务"""
        print("🎯 开始常识推理任务训练...")
        
        # 设置tokenizer为左填充
        self.tokenizer.padding_side = "left"

        class HFDataset(Dataset):
            def __init__(self, data):
                self.data = data
            def __len__(self):
                return len(self.data)
            def __getitem__(self, idx):
                return self.data[idx]

        def _convert(samples):
            """将样本转换为HF兼容格式"""
            data = []
            for sample in samples:
                encoded_candidates, option_lens = encode_prompt(
                    self.task, self.task.get_template(), [], sample,
                    self.tokenizer, max_length=self.args.max_length,
                    generation=self.task.generation,
                    generation_with_gold=True,
                    max_new_tokens=50
                )
                
                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)

                if self.args.train_as_classification:
                    data.append([{
                        "input_ids": encoded_candidates[_i], 
                        "labels": correct_candidate_id,
                        "option_len": option_lens[_i], 
                        "num_options": len(sample.candidates)
                    } for _i in range(len(encoded_candidates))])
                elif self.args.only_train_option:
                    data.append({
                        "input_ids": encoded_candidates[correct_candidate_id],
                        "labels": encoded_candidates[correct_candidate_id],
                        "option_len": option_lens[correct_candidate_id]
                    })
                else:
                    data.append({
                        "input_ids": encoded_candidates[correct_candidate_id],
                        "labels": encoded_candidates[correct_candidate_id]
                    })
            return data

        # 转换数据集
        with count_time("Tokenizing training samples"):
            train_dataset = HFDataset(_convert(train_samples))
            eval_dataset = HFDataset(_convert(eval_samples))

        # 🔧 设置模型前向传播包装
        if self.args.only_train_option:
            self.model.original_forward = self.model.forward
            self.model.forward = forward_wrap_with_option_len.__get__(self.model, type(self.model))

        # 数据整理器
        collator = DataCollatorWithPaddingAndNesting(self.tokenizer, pad_to_multiple_of=8) if self.args.train_as_classification else DataCollatorForTokenClassification(self.tokenizer, pad_to_multiple_of=8)

        # 🆕 自定义回调类
        class QuantumMoECommonsenseCallback(TrainerCallback):
            def __init__(self, framework):
                self.framework = framework
                
            def on_log(self, args, state: TrainerState, control: TrainerControl, model=None, logs=None, **kwargs):
                """记录训练日志"""
                if logs:
                    if "loss" in logs:
                        log_data = {
                            "step": state.global_step,
                            "epoch": round(state.epoch, 3),
                            "training_loss": round(logs["loss"], 6),
                            "learning_rate": logs.get("learning_rate", 0)
                        }
                        self.framework.exp_logger.info(log_data)
                    
                    # 评估结果记录
                    eval_metrics = {k: v for k, v in logs.items() if k.startswith("eval_")}
                    if eval_metrics:
                        eval_data = {
                            "step": state.global_step,
                            "epoch": round(state.epoch, 3),
                            "evaluation": {k.replace("eval_", ""): round(v, 4) if isinstance(v, float) else v 
                                         for k, v in eval_metrics.items()}
                        }
                        self.framework.exp_logger.info(eval_data)
                        
                        if "eval_accuracy" in eval_metrics:
                            print(f"🎯 [Step {state.global_step}] Accuracy: {eval_metrics['eval_accuracy']:.4f}")

        # 🆕 自定义Trainer类
        class QuantumMoETrainer(Trainer):
            def evaluate(self_trainer, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
                """自定义评估函数"""
                self.model.eval()
                with torch.no_grad():
                    eval_dataset = eval_dataset if eval_dataset is not None else self_trainer.eval_dataset
                    
                    # 标准评估流程
                    eval_dataloader = self_trainer.get_eval_dataloader(eval_dataset)
                    start_time = time.time()
                    
                    eval_loop = self_trainer.prediction_loop if self_trainer.args.use_legacy_prediction_loop else self_trainer.evaluation_loop
                    output = eval_loop(
                        eval_dataloader, 
                        description="Evaluation",
                        prediction_loss_only=True if self_trainer.compute_metrics is None else None,
                        ignore_keys=ignore_keys, 
                        metric_key_prefix=metric_key_prefix
                    )

                    # 🔧 使用我们的常识推理评估
                    dev_metrics = self.evaluate_commonsense([], eval_samples)
                    
                    # 更新结果字典
                    for m in dev_metrics:
                        output.metrics[metric_key_prefix + '_' + m] = dev_metrics[m]

                    self_trainer.log(output.metrics)
                    self_trainer.control = self_trainer.callback_handler.on_evaluate(
                        self_trainer.args, self_trainer.state, self_trainer.control, output.metrics
                    )

                self.model.train()
                return output.metrics

        # 设置训练参数
        self.args.metric_for_best_model = 'eval_' + getattr(self.task, "metric_name", "accuracy")
        self.args.greater_is_better = True

        # 创建trainer
        trainer = QuantumMoETrainer(
            model=self.model,
            args=self.args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=collator,
        )
        
        trainer.add_callback(QuantumMoECommonsenseCallback(self))

        # 开始训练
        self.exp_logger.info("🚀 开始量子MoE常识推理训练")
        trainer.train()
        
        # 保存模型
        if self.args.save_model:
            trainer.save_model()
        
        # 恢复forward函数
        if self.args.only_train_option:
            if type(self.model) == FSDP:
                self.model._fsdp_wrapped_module.forward = self.model._fsdp_wrapped_module.original_forward
            else:
                self.model.forward = self.model.original_forward

        self.model = trainer.model

    # 🔧 保留原有的量子组件方法
    def replace_with_hybrid_quantum_moe_layers(self, model):
        """替换为量子MoE层（保持原有逻辑）"""
        # [这里保留你原有的替换逻辑]
        pass
    
    def freeze_classical_parameters(self, model):
        """冻结经典参数（保持原有逻辑）"""
        # [这里保留你原有的冻结逻辑]
        pass

    # 🆕 统一的训练入口
    def train_task(self):
        """根据模式选择训练方法"""
        if self.args.mode == "wikitext":
            # WikiText语言建模
            return self.simple_train_wikitext()
        elif self.args.mode == "commonsense":
            # 常识推理任务
            if self.task is None:
                raise ValueError("常识推理模式需要提供task对象")
            
            # 采样训练集
            train_sets, dev_sets, test_sets = self.task.sample_train_sets(
                num_train=self.args.num_train,
                num_dev=self.args.num_dev,
                num_eval=self.args.num_eval,
                seed=self.args.train_set_seed
            )
            
            train_samples = train_sets[0]
            dev_samples = dev_sets[0] if dev_sets[0] else []
            test_samples = test_sets[0]
            
            print(f"📊 数据统计:")
            print(f"  训练样本: {len(train_samples)}")
            print(f"  验证样本: {len(dev_samples)}")  
            print(f"  测试样本: {len(test_samples)}")
            
            # 训练
            self.train_commonsense(train_samples, dev_samples)
            
            # 最终评估
            if test_samples:
                metrics = self.evaluate_commonsense([], test_samples)
                self.exp_logger.info("=== 最终测试结果 ===")
                self.exp_logger.info(metrics)
                return metrics
        else:
            raise ValueError(f"不支持的模式: {self.args.mode}")

def parse_args():
    parser = HfArgumentParser(OurArguments)
    args = parser.parse_args_into_dataclasses()[0]
    return args

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)

def main():
    args = parse_args()
    set_seed(args.seed)

    # 初始化实验日志
    filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
    exp_logger = ExperimentLogger(
        base_log_dir="./logs",
        experiment_name="quantum_moe_commonsense",
        filename_without_ext=filename_without_ext
    )
    exp_logger.save_config(args)

    # 🆕 根据模式创建任务
    task = None
    if args.mode == "commonsense":
        task = get_task(args.task_name)
        exp_logger.info(f"加载任务: {args.task_name}")

    # 创建框架
    framework = Framework(args, task=task, exp_logger=exp_logger)
    
    # 开始训练
    exp_logger.info(f"=== 开始{args.mode.upper()}模式训练 ===")
    results = framework.train_task()
    
    # 记录最终结果
    if results:
        exp_logger.finalize(results)
        write_metrics_to_file(results, f"./results/{args.task_name}_quantum_moe.json")

if __name__ == "__main__":
    main()
