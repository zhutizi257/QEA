# roberta-base模型 适用于多种数据集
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
    def __init__(self, d_model, total_training_steps=200000,
                 # ➕ ADDED: 退火与初始偏置可配置
                 temp_start: float = 1.0,      # 🔧 CHANGED: 默认从1.0开始
                 temp_end: float = 0.4,        # ➕ ADDED
                 anneal_steps: int = 3000,     # ➕ ADDED
                 init_bias: float = 1.5):      # ➕ ADDED
        super().__init__()
        self.gate = nn.Linear(d_model, 2)

        # 🔧 CHANGED: 让 gate 起步不破坏原模型——权重置0，只靠 bias 控制起始路由（偏向经典）
        nn.init.zeros_(self.gate.weight)                             # 🔧 CHANGED
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([init_bias, -init_bias]))  # 🔧 CHANGED

        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 🔧 CHANGED: 移除“强制量子”阶段，统一用软路由 + 温度退火
        self.temp_start = temp_start         # 🔧 CHANGED
        self.temp_end = temp_end             # ➕ ADDED
        self.anneal_steps = max(1, anneal_steps)  # ➕ ADDED

    def _current_temperature(self):
        """线性退火温度"""
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        t = min(1.0, step / self.anneal_steps)
        return self.temp_start + t * (self.temp_end - self.temp_start)

    def update_step(self):
        if isinstance(self.training_step, torch.Tensor):
            self.training_step += 1
        else:
            self.training_step = torch.tensor(self.training_step + 1)

    def get_routing_status(self):
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        temperature = self._current_temperature()
        return {
            'step': step,
            'phase': 'soft_routing',                  # 🔧 CHANGED: 固定为软路由
            'stage_info': f"软路由+退火 (T={temperature:.3f})",  # 🔧 CHANGED
            'temperature': temperature,
            'progress': min(1.0, step / max(1, self.total_training_steps)),
            'use_soft_routing': True
        }

    def calculate_enhanced_routing_loss(self, routing_weights, logits):
        """更轻的正则：轻度熵正则 + 负载均衡，避免小数据集过正则化"""
        loss_weight = 0.005  # 🔧 CHANGED: 更小
        losses = []
        # 负载均衡
        expert_usage = routing_weights.mean(dim=[0, 1])  # [2]
        balance_loss = torch.var(expert_usage)
        losses.append(balance_loss * loss_weight)
        # 熵
        routing_probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(routing_probs * torch.log(routing_probs + 1e-8), dim=-1).mean()
        losses.append(entropy * (loss_weight * 0.1))
        return sum(losses)

    def forward(self, x, force_evaluation_mode=False):
        logits = self.gate(x)  # [B,S,2]
        temperature = self._current_temperature()        # 🔧 CHANGED
        routing_weights = F.softmax(logits / temperature, dim=-1)  # 🔧 CHANGED

        routing_loss = self.calculate_enhanced_routing_loss(routing_weights, logits)  # 🔧 CHANGED
        return routing_weights, routing_loss, "soft_routing", temperature            # 🔧 CHANGED

class QuantumFFN(nn.Module):
    def __init__(self, d_model, n_qubits, q_device, n_layers=3, dropout_p: float = 0.0):  # ➕ ADDED dropout_p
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

        # ➕ ADDED: 轻微 dropout，减小过拟合（SST-2很小）
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.GELU(),
            nn.Dropout(dropout_p),             # ➕ ADDED
            nn.Linear(16, d_model)
        )

        # 🔧 CHANGED: 量子增量门控以“零”起步（不破坏预训练）——训练中逐渐学非零
        self.scale = nn.Parameter(torch.zeros(1))        # 🔧 CHANGED (原来是 ones)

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
        x_proj = self.proj_in(x)                           # [B,S,Q]
        flat = x_proj.view(-1, x_proj.size(-1))            # [B*S, Q]

        q_out = self.quantum_layer(flat)
        if torch.is_complex(q_out):
            q_out = q_out.real

        out = self.proj_out(q_out)                         # [B*S, H]

        # 🔧 CHANGED: 只输出“增量”，且增量*scale(从0起步)
        out = self.scale * out                             # 🔧 CHANGED
        return out.view(*orig_shape, self.d_model)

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

class QuantumMoEFFN(nn.Module):
    def __init__(self, original_ffn_components, d_model, n_qubits=8, q_device="default.qubit",
                 total_training_steps=200000,
                 # ➕ ADDED: router 超参透传
                 temp_start: float = 1.0, temp_end: float = 0.4, anneal_steps: int = 3000, init_bias: float = 1.5):
        super().__init__()
        self.d_model = d_model
        self.classical_expert = nn.ModuleDict(original_ffn_components)

        self.quantum_expert = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits,
            q_device=q_device,
            # ➕ ADDED: 轻微 dropout 抑制过拟合
            n_layers=3,
            dropout_p=0.1                              # ➕ ADDED
        )

        # 🔧 CHANGED: Router 采用软路由+退火+偏置
        self.router = SoftToHardRouter(d_model, total_training_steps,
                                       temp_start=temp_start, temp_end=temp_end,
                                       anneal_steps=anneal_steps, init_bias=init_bias)  # 🔧 CHANGED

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
            gate = self.classical_expert.get('act_fn', F.silu)(gate)
            hidden = gate * up
            output = self.classical_expert['down_proj'](hidden)
        else:
            raise ValueError(f"不支持的FFN结构: {list(self.classical_expert.keys())}")
        return output

    def forward(self, x, force_evaluation_mode=False):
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

        classical_weight = routing_weights[:, :, 0:1]
        quantum_weight  = routing_weights[:, :, 1:2]
        combined_output = classical_output * classical_weight + quantum_output * quantum_weight

        # 统计
        self.classical_usage_count += classical_weight.sum().long()
        self.quantum_usage_count  += quantum_weight.sum().long()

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
            # 🔧 CHANGED: 用“Q/V 注入式量子注意力”，不再替换为自定义整块注意力
            print(f"层创建：对注意力的 Q 与 V 注入量子增量 (qubits={n_qubits_attention})")
            # ➕ ADDED (用新包装器替换原 attention)
            self.attention = QuantumizeQVAttention(
                original_attn=original_layer.attention,
                n_qubits=n_qubits_attention,
                q_device=q_device,
                q_dropout=0.0
            )
            # ❌ REMOVED: 不再需要 self.attn_scale（由原 output 负责残差与归一化）
            self.attn_scale = None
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

        # 注意力前的 LayerNorm（保持和原模型一致）
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        elif hasattr(self, 'self_attn_layer_norm'):
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # ===== 注意力计算 =====
        if self.quantize_attention:
            try:
                # 🔧 CHANGED: 直接调用“Q/V量子注意力包装器”
                #    它内部已完成：softmax、dropout、dense、残差、LayerNorm（沿用HF的 self.output）
                attn_outputs = self.attention(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    head_mask=layer_head_mask,
                    encoder_hidden_states=kwargs.get("encoder_hidden_states", None),
                    encoder_attention_mask=kwargs.get("encoder_attention_mask", None),
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                )
                # 🔧 CHANGED: 包装器已经输出“attention_output”，不再额外 residual 相加
                hidden_states = attn_outputs[0] if isinstance(attn_outputs, tuple) else attn_outputs
                attn_weights = attn_outputs[1] if (output_attentions and isinstance(attn_outputs, tuple)) else None
                present_key_value = None
            except Exception as e:
                print(f"Q/V 量子注意力错误: {e}")
                # 回退：使用一个安全 MultiheadAttention（保持你原来的 fallback 逻辑）
                if not hasattr(self, '_fallback_attention'):
                    self._fallback_attention = nn.MultiheadAttention(
                        self.d_model, self.n_heads, batch_first=True
                    ).to(hidden_states.device)
                fallback_output, _ = self._fallback_attention(hidden_states, hidden_states, hidden_states)
                hidden_states = residual + fallback_output
                attn_weights = None
                present_key_value = None
        else:
            # （保持你的经典注意力分支不变）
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

        # 🔧 CHANGED: 量子注意力分支不需要再做 residual 加和，这里只对“经典注意力”做保持
        if not self.quantize_attention:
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
# ★ 修改：专用于 Roberta 的混合层，把 Attention 换成“Q/V 量子注入”
# ★ 修改版：RobertaHybridLayer 支持“注意力量子化”和“FFN→MoE”两个独立开关
class RobertaHybridLayer(nn.Module):
    def __init__(self, 
                 original_layer, 
                 d_model, 
                 n_heads,
                 q_device="default.qubit",
                 # ➕ ADDED: 两个开关
                 enable_quantum_attention: bool = True,
                 enable_ffn_moe: bool = True,
                 # ➕ ADDED: 超参
                 n_qubits_attention: int = 4,
                 n_qubits_ffn: int = 8):
        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.layer_type = ("moe" if enable_ffn_moe else "classical")

        # ===== 注意力部分 =====
        if enable_quantum_attention:
            # 🔧 CHANGED: 用 Q/V 注入式量子注意力包装原生 attention
            self.attention = QuantumizeQVAttention(
                original_attn=original_layer.attention,
                n_qubits=n_qubits_attention,
                q_device=q_device,
                q_dropout=0.0
            )
        else:
            # 保留原注意力
            self.attention = original_layer.attention

        # ===== FFN 部分 =====
        if enable_ffn_moe:
            original_ffn_components = {
                'fc1': original_layer.intermediate.dense,
                'fc2': original_layer.output.dense,
                'activation_fn': original_layer.intermediate.intermediate_act_fn
            }
            self.ffn = QuantumMoEFFN(
                original_ffn_components=original_ffn_components,
                d_model=d_model,
                n_qubits=n_qubits_ffn,
                q_device=q_device,
                total_training_steps=200000,
                temp_start=getattr(original_layer, 'temp_start', 1.0) if hasattr(original_layer, 'temp_start') else 1.0,
                temp_end=0.4, anneal_steps=3000, init_bias=1.5
            )
            self.output_dropout = original_layer.output.dropout
            self.output_layernorm = original_layer.output.LayerNorm
        else:
            # 🔧 CHANGED: 保留原 FFN
            self.intermediate = original_layer.intermediate
            self.output = original_layer.output

        # 标记开关用于 forward 分支
        self.enable_quantum_attention = enable_quantum_attention
        self.enable_ffn_moe = enable_ffn_moe

    def update_routing_step(self):
        if self.enable_ffn_moe and hasattr(self.ffn, 'router'):
            self.ffn.router.update_step()

    def get_routing_info(self):
        if self.enable_ffn_moe and hasattr(self.ffn, 'router'):
            info = self.ffn.router.get_routing_status()
            stats = self.ffn.get_expert_usage_stats()
            return {**info, **stats}
        return {}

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
        # ===== 注意力（若启用量子包装，其内部已做 residual+LayerNorm） =====
        attn_outputs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
        )
        attention_output = attn_outputs[0] if isinstance(attn_outputs, tuple) else attn_outputs
        attn_probs = attn_outputs[1] if output_attentions else None

        # ===== FFN =====
        if self.enable_ffn_moe:
            ffn_out, routing_loss, _, _ = self.ffn(attention_output)
            ffn_out = self.output_dropout(ffn_out)
            layer_output = self.output_layernorm(ffn_out + attention_output)
            outputs = (layer_output,)
            if output_attentions:
                outputs = outputs + (attn_probs,)
            outputs = outputs + (routing_loss,)
            return outputs
        else:
            # 保留原 FFN（intermediate + output(residual+layernorm)）
            intermediate_output = self.intermediate(attention_output)
            layer_output = self.output(intermediate_output, attention_output)
            outputs = (layer_output,)
            if output_attentions:
                outputs = outputs + (attn_probs,)
            # 不含 routing_loss
            return outputs

# ➕ ADDED: Per-head 量子增量块（用于 Q/V）
class QuantumPerHeadBlock(nn.Module):
    def __init__(self, head_dim: int, n_qubits: int, q_device: str, n_layers: int = 2, dropout_p: float = 0.0):
        super().__init__()
        self.head_dim = head_dim
        self.n_qubits = n_qubits

        self.proj_in = nn.Sequential(
            nn.Linear(head_dim, n_qubits),
            nn.GELU(),
            nn.LayerNorm(n_qubits)
        )
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, head_dim),
            nn.Dropout(dropout_p)
        )

        # 量子层：输入长度 = n_qubits
        dev = qml.device(q_device, wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode(inputs, weights):
            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real

            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.RY(weights[l, i, 0], wires=i)
                    qml.RZ(weights[l, i, 1], wires=i)
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 2)}
        self.quantum = qml.qnn.TorchLayer(qnode, weight_shapes)

        # 从 0 起步的缩放：输出的是“增量”，不破坏预训练分布
        self.scale = nn.Parameter(torch.zeros(1))

        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x_bhsd: torch.Tensor) -> torch.Tensor:
        """
        期望: x_bhsd 形状是 [B, H, S, D]，其中 D == self.head_dim
        """
        B, H, S, D = x_bhsd.shape

        # 🔒 Guard: 立刻发现维度错位（比如把 S=256 当成 D 送进来）
        if D != self.head_dim:
            raise RuntimeError(
                f"[QuantumPerHeadBlock] head_dim mismatch: got D={D}, expected {self.head_dim}. "
                f"Check _transpose_for_scores: it must output [B,H,S,D]."
            )

        flat = x_bhsd.reshape(-1, D)              # [(B*H*S), D]
        z = self.proj_in(flat)                    # [(B*H*S), n_qubits]
        qz = self.quantum(z)                      # [(B*H*S), n_qubits]
        if torch.is_complex(qz): 
            qz = qz.real
        delta = self.proj_out(qz)                 # [(B*H*S), D]
        delta = self.scale * delta
        return delta.reshape(B, H, S, D)


# ➕ ADDED: 注入式 Q/V 量子增强的 Attention 包装器
class QuantumizeQVAttention(nn.Module):
    def __init__(self, original_attn: nn.Module, n_qubits: int, q_device: str, q_dropout: float = 0.0):
        """
        original_attn: HF 的 RobertaAttention 实例（含 self 和 output）
        仅对 SelfAttention 的 Q、V 做量子增量；K 保持经典
        """
        super().__init__()
        self.orig = original_attn

        # 从原注意力读出配置
        self.num_heads = self.orig.self.num_attention_heads
        self.head_dim  = self.orig.self.attention_head_size
        assert (self.orig.self.all_head_size == self.num_heads * self.head_dim)

        # 两个 per-head 量子块：分别用于 Q 和 V（K 保持经典）
        self.q_block = QuantumPerHeadBlock(self.head_dim, n_qubits, q_device, n_layers=2, dropout_p=q_dropout)
        self.v_block = QuantumPerHeadBlock(self.head_dim, n_qubits, q_device, n_layers=2, dropout_p=q_dropout)

    # 🔧 FIX: 正确的 Q/K/V reshape，仅需一次 permute
    def _transpose_for_scores(self, x_bsd: torch.Tensor) -> torch.Tensor:
        """
        输入:  x_bsd  [B, S, (H*D)]
        输出:  x_bhsd [B, H, S, D]
        """
        new_shape = x_bsd.size()[:-1] + (self.num_heads, self.head_dim)  # [B,S,H,D]
        x = x_bsd.view(*new_shape)                                       # [B,S,H,D]
        return x.permute(0, 2, 1, 3)                                     # [B,H,S,D]


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
    ):
        """
        完整复刻 RobertaAttention.forward 逻辑，但在形成 q,k,v 之后，
        对 q 和 v 施加 per-head 量子“增量”，其余（softmax/mask/dropout/output）保持原生实现。
        """
        # === 1) 线性得到混合 q/k/v（沿用原权重） ===
        if encoder_hidden_states is not None:
            # Cross-Attention 分支
            query_layer = self.orig.self.query(hidden_states)
            key_layer   = self.orig.self.key(encoder_hidden_states)
            value_layer = self.orig.self.value(encoder_hidden_states)
            attention_mask = encoder_attention_mask
        else:
            # Self-Attention 分支
            query_layer = self.orig.self.query(hidden_states)
            key_layer   = self.orig.self.key(hidden_states)
            value_layer = self.orig.self.value(hidden_states)

        # 形状变换 -> [B,H,S,D]
        query_layer = self._transpose_for_scores(query_layer)
        key_layer   = self._transpose_for_scores(key_layer)
        value_layer = self._transpose_for_scores(value_layer)

        # === 2) ⚡️对 Q、V 施加量子增量（K 保持经典） ===
        # ➕ ADDED (量子增强点位)
        q_delta = self.q_block(query_layer)   # [B,H,S,D]
        v_delta = self.v_block(value_layer)   # [B,H,S,D]
        query_layer = query_layer + q_delta
        value_layer = value_layer + v_delta

        # === 3) 打分 -> softmax ===
        # [B,H,S,S]
        attn_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask  # HF 的 mask 已是加性形式

        attn_probs = nn.functional.softmax(attn_scores, dim=-1)
        attn_probs = self.orig.self.dropout(attn_probs)

        if head_mask is not None:
            attn_probs = attn_probs * head_mask

        # === 4) 加权求和 -> 合并 heads ===
        context_layer = torch.matmul(attn_probs, value_layer)  # [B,H,S,D]
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()  # [B,S,H,D]
        new_context_shape = context_layer.size()[:-2] + (self.num_heads * self.head_dim,)
        context_layer = context_layer.view(*new_context_shape)  # [B,S,all_head_size]

        # === 5) 走原始 output 分支（dense + dropout + residual + LayerNorm） ===
        attn_output = self.orig.output(context_layer, hidden_states)

        if output_attentions:
            # 转回 [B,H,S,S]
            return attn_output, attn_probs
        return attn_output

@dataclass
class OurArguments(TrainingArguments):
    enable_quantum_attention: bool = True     # 对注意力的 Q/V 注入式量子化
    enable_ffn_moe: bool = True               # 把 FFN 换为 量子MoE

    # ➕ ADDED: 注意力的层选择（两种方式二选一；indices 优先）
    last_n_attn_layers: int = 0               # 0表示不用“最后N层”策略；>0时启用
    attn_layer_indices: str = ""              # 逗号分隔的层索引；例如 "8,9,10,11"

    # 🔁 已存在：MoE 的层选择
    last_n_moe_layers: int = 0                # 你已有该字段，保留默认 4
    moe_layer_indices: str = ""               # ➕ ADDED：逗号分隔层索引（优先于 last_n_moe_layers）

    # ⚙️ 量子比特数
    n_qubits_attention: int = 4               # 对 Q/V 注入的量子比特
    n_qubits: int = 4                         # MoE/FFN 的量子比特（已存在，保留）
    
    base_log_dir: str = "./logs1"
    full_eval_steps: int = 1000
    eval_subset_ratio: Optional[float] = 0.2
    eval_subset_seed: Optional[int] = 42
    eval_max_samples: Optional[int] = None
    eval_progress: bool = True

    task_type: str = "cls"
    task_name: Optional[str] = None
    train_file: Optional[str] = None
    validation_file: Optional[str] = None
    test_file: Optional[str] = None
    max_seq_length: int = 256
    pad_to_max_length: bool = True

    num_labels: int = 2
    metric_for_best_model: str = "accuracy"
    eval_strategy: str = "steps"
    eval_steps: int = 500
    logging_steps: int = 50
    model_name: str = name

    save_model_path: str = "./saved_quantum_model"
    save_final_model: bool = True
    save_checkpoint_steps: int = 50
    save_tokenizer: bool = True
    push_to_hub: bool = False
    hub_model_id: str = None

    use_quantum: bool = True
    n_qubits: int = 8
    q_device: str = "default.qubit"
    freeze_classical: bool = True

    use_quantum_attention: bool = True
    n_qubits_attention: int = 4
    attention_quantum_layers: int = 2
    local_attention_window_size: int = 16
    local_attention_qubits: int = 4
    quantum_attention_scale: float = 0.1

    use_quantum_moe: bool = True
    moe_transition_steps: int = 80000
    # 🔧 CHANGED: 路由损失权重从 0.01 降到 0.001（小数据集更稳）
    moe_routing_loss_weight: float = 0.001  # 🔧 CHANGED

    # 🔧 CHANGED: 典型 GLUE 微调超参
    max_steps: int = 6000                   # 🔧 CHANGED (≈若干 epoch，可按需再调)
    train_batch_size: int = 2
    eval_batch_size: int = 2
    learning_rate: float = 2e-5             # 🔧 CHANGED (BERT家族推荐量级)
    weight_decay: float = 0.01              # 🔧 CHANGED
    warmup_ratio: float = 0.06              # 🔧 CHANGED (更稳定的 warmup)
    gradient_accumulation_steps: int = 16   # ➕ ADDED (有效 batch≈32)

    seq_len: int = 128
    overwrite_output_dir: bool = True
    output_dir: str = './trained_models/test'
    train_set_seed: int = 2718281
    seed: int = 42
    result_file: str = None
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

    # ➕ ADDED: 只在顶层替换为量子MoE，避免改动过深层
    last_n_moe_layers: int = 4              # ➕ ADDED (默认只替换最后4层)

    # ➕ ADDED: Router 退火 & 初始偏置（偏向经典）
    router_temp_start: float = 1.0          # ➕ ADDED
    router_temp_end: float = 0.4            # ➕ ADDED
    router_anneal_steps: int = 3000         # ➕ ADDED
    router_init_bias: float = 1.5           # ➕ ADDED (bias->[+b,-b] 让经典路径先占优)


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

        if args.task_name is not None:
            ds = load_dataset("glue", args.task_name)

            # 【修改】只有非 STS-B 才用 label names 推断 num_labels
            if args.task_name.lower() != "stsb":
                label_names = ds["train"].features["label"].names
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
                enc = self.tokenizer(*texts, max_length=args.max_seq_length, truncation=True, padding=pad)
                return enc

            ds = ds.map(preprocess, batched=True)
            train_ds = ds["train"]
            # 【保持】MNLI 用 matched 验证集
            eval_ds = ds["validation_matched"] if args.task_name == "mnli" else ds["validation"]
            test_ds = ds.get("test_matched" if args.task_name == "mnli" else "test", None)
            return train_ds, eval_ds, test_ds

        # 【保持】自定义数据分支
        data_files = {}
        if args.train_file:      data_files["train"] = args.train_file
        if args.validation_file: data_files["validation"] = args.validation_file
        if args.test_file:       data_files["test"] = args.test_file

        ext = (args.train_file or args.validation_file or args.test_file).split(".")[-1]
        assert ext in ("csv", "json"), "Only csv/json supported"

        ds = load_dataset(ext, data_files=data_files)

        cols = ds["train"].column_names
        has_pair = all(k in cols for k in ("sentence1", "sentence2"))
        text_keys = ("sentence1", "sentence2") if has_pair else ("text", None)

        if "label" not in cols:
            raise ValueError("自定义数据需要包含 label 列")

        def preprocess(examples):
            s1 = text_keys[0]
            s2 = text_keys[1]
            texts = (examples[s1],) if s2 is None else (examples[s1], examples[s2])
            enc = self.tokenizer(*texts, max_length=args.max_seq_length, truncation=True, padding=pad)
            return enc

        ds = ds.map(preprocess, batched=True)
        train_ds = ds.get("train", None)
        eval_ds = ds.get("validation", None)
        test_ds = ds.get("test", None)
        return train_ds, eval_ds, test_ds

    def train_text_classification(self, train_ds, eval_ds):
        def collate_fn(features):
            labels = [f["label"] for f in features]
            batch = self.tokenizer.pad(
                {k: [f[k] for f in features] for k in features[0] if k in ["input_ids", "attention_mask", "token_type_ids"]},
                padding="longest", return_tensors="pt",
            )
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
            return batch

        self.exp_logger.info(f"训练集样本数 = {len(train_ds)}")
        self.exp_logger.info(f"验证集样本数 = {len(eval_ds)}")

        # ⚠️ 小数据集 DataLoader 也可能成为瓶颈，适度开 workers
        train_loader = DataLoader(train_ds, batch_size=self.args.train_batch_size, shuffle=True, 
                                collate_fn=collate_fn, num_workers=2, pin_memory=True)   # FIX: num_workers/pin_memory
        eval_loader_full = DataLoader(eval_ds, batch_size=self.args.eval_batch_size, shuffle=False, 
                                    collate_fn=collate_fn, num_workers=2, pin_memory=True)  # 可选
        eval_loader_subset = self.make_eval_loader(
            eval_ds, collate_fn, ratio=self.args.eval_subset_ratio or 0.2,
            max_samples=self.args.eval_max_samples, seed=self.args.eval_subset_seed
        )

        if self.args.use_quantum and self.args.freeze_classical:
            self.freeze_classical_parameters(self.model)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=self.args.learning_rate, weight_decay=self.args.weight_decay)

        total_opt_steps = self.args.max_steps
        warmup_steps = max(1, int(self.args.warmup_ratio * total_opt_steps))
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_opt_steps)

        self.exp_logger.info(f"可训练参数总数: {sum(p.numel() for p in trainable_params):,}")

        grad_accum = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1)))
        global_step = 0
        accum_step = 0  # FIX: 新增累积计数器（之前用 global_step 做模运算是错的）

        pbar = tqdm(total=total_opt_steps, desc="Training (Quantum MoE - Classification)")
        recent_losses, recent_routing_losses = [], []

        self.model.train()
        optimizer.zero_grad()

        while global_step < total_opt_steps:
            for batch in train_loader:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}

                outputs = self.model(**batch)
                main_loss = outputs.loss / grad_accum  # FIX: 对 loss 进行平均
                routing_loss, moe_layer_count = self._collect_routing_loss_from_layers()
                total_loss = main_loss + (self.args.moe_routing_loss_weight * routing_loss / grad_accum)  # FIX

                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"异常损失: {float(total_loss)}")
                    optimizer.zero_grad()
                    continue

                total_loss.backward()
                accum_step += 1  # FIX: 只用累积计数器做模运算

                if accum_step % grad_accum == 0:  # FIX: 每累积 N 次，再真正 step 一次
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    self._safe_update_routers()

                    recent_losses.append(float(main_loss.item() * grad_accum))
                    recent_routing_losses.append(float(routing_loss.item()))
                    if len(recent_losses) > 100:
                        recent_losses.pop(0); recent_routing_losses.pop(0)

                    global_step += 1
                    self._global_step = global_step  # FIX: 让日志/路由统计能拿到当前 step

                    avg_loss = sum(recent_losses)/len(recent_losses)
                    avg_routing = sum(recent_routing_losses)/len(recent_routing_losses) if recent_routing_losses else 0.0

                    postfix = {
                        'Loss': f'{recent_losses[-1]:.4f}',
                        'AvgLoss': f'{avg_loss:.4f}',
                        'Route': f'{avg_routing:.4f}',
                        'MoE': f'{moe_layer_count}',
                        'Step': f'{global_step}/{total_opt_steps}'
                    }
                    # 平均量子占比
                    try:
                        stats = self._collect_routing_stats()
                        total_q_ratio, cnt = 0.0, 0
                        for _, info in stats.items():
                            if info.get('has_moe', False) and info.get('usage_stats'):
                                q_ratio = info['usage_stats'].get('quantum_ratio', None)
                                if q_ratio is not None:
                                    total_q_ratio += float(q_ratio); cnt += 1
                        if cnt > 0:
                            postfix['Q%'] = f'{(total_q_ratio/cnt):.1%}'
                    except Exception:
                        pass

                    pbar.set_postfix(postfix)
                    pbar.update(1)

                    # 评估（基于优化器步）
                    if global_step > 0 and (global_step % self.args.full_eval_steps == 0):
                        m = self.evaluate_text_classification(eval_loader_full)
                        self.exp_logger.info(f"[Eval-FULL] step={global_step} acc={m.get('accuracy', 0):.4f} "
                                            f"f1={m.get('f1', 0):.4f} pearson={m.get('pearson', 0):.4f} "
                                            f"spearman={m.get('spearman', 0):.4f} mcc={m.get('mcc', 0):.4f}")
                        self.model.train()
                    elif global_step > 0 and (global_step % self.args.eval_steps == 0):
                        m = self.evaluate_text_classification(eval_loader_subset)
                        self.exp_logger.info(f"[Eval-20%] step={global_step} acc={m.get('accuracy', 0):.4f} "
                                            f"f1={m.get('f1', 0):.4f} pearson={m.get('pearson', 0):.4f} "
                                            f"spearman={m.get('spearman', 0):.4f} mcc={m.get('mcc', 0):.4f}")
                        self.model.train()

                    if global_step >= total_opt_steps:
                        break
            # end for
        # end while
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

                    # [改动]：删掉逐步 print，防止刷屏影响 tqdm 重绘
                    # 原来是：
                    # if moe_layer_count == 1:
                    #     print(f"层{layer_idx}路由损失: {float(layer_routing_loss):.6f}")

                    # [可选改进]：按 logging_steps 间隔用 logger 记录（不会破坏 tqdm）
                    try:
                        # 只有当在训练循环里把 step 写进 self._global_step 时，这段才会生效；
                        # 没写也没关系，不会报错。
                        step_val = getattr(self, "_global_step", None)
                        log_every = int(getattr(self.args, "logging_steps", 0) or 0)
                        if (step_val is not None) and log_every > 0 and (step_val % log_every == 0) and moe_layer_count == 1:
                            pass
                            # 用实验 logger，避免 print 干扰 tqdm
                            # self.exp_logger.info(f"[step={step_val}] 层{layer_idx}路由损失: {float(layer_routing_loss):.6f}")
                    except Exception:
                        pass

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

        trainable_keywords = [
            'quantum_expert',
            'router',
            'classifier',
            'layernorm', 'LayerNorm',
            'embeddings.LayerNorm',
            'gate_proj',
            'scale'
        ]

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
        assert hasattr(model, 'roberta') and hasattr(model.roberta, 'encoder') \
            and hasattr(model.roberta.encoder, 'layer'), "当前替换函数仅支持 Roberta 结构"

        d_model  = model.config.hidden_size
        n_heads  = model.config.num_attention_heads
        layers   = model.roberta.encoder.layer
        L        = len(layers)
        device   = next(model.parameters()).device

        # ===== 读取开关 =====
        enable_qattn_all = bool(getattr(self.args, "enable_quantum_attention", True))
        enable_moe_all   = bool(getattr(self.args, "enable_ffn_moe", True))

        # ===== 解析“显式层索引”优先（字符串，例如 "8,9,10,11"） =====
        def parse_indices(s: str):
            s = (s or "").strip()
            if not s: return set()
            toks = [t.strip() for t in s.split(",") if t.strip() != ""]
            idxs = set()
            for t in toks:
                try:
                    i = int(t)
                    if 0 <= i < L:
                        idxs.add(i)
                except:
                    pass
            return idxs

        attn_indices = parse_indices(getattr(self.args, "attn_layer_indices", ""))
        moe_indices  = parse_indices(getattr(self.args, "moe_layer_indices", ""))

        # ===== 若未显式指定，则走“最后 N 层”策略（N=0 表示不用此策略） =====
        if not attn_indices:
            n_attn = int(getattr(self.args, "last_n_attn_layers", 0) or 0)
            if enable_qattn_all and n_attn > 0:
                n_attn = max(1, min(n_attn, L))
                attn_indices = set(range(L - n_attn, L))  # 最后 n 层
        if not moe_indices:
            n_moe = int(getattr(self.args, "last_n_moe_layers", 0) or 0)
            if enable_moe_all and n_moe > 0:
                n_moe = max(1, min(n_moe, L))
                moe_indices = set(range(L - n_moe, L))    # 最后 n 层

        # ===== 若两侧都为空，但全局开关为 True，维持“对全部层启用”的旧行为 =====
        if enable_qattn_all and not attn_indices:
            attn_indices = set(range(L))
        if enable_moe_all and not moe_indices:
            moe_indices = set(range(L))

        print(f"  - 总层数: {L}")
        print(f"  - 启用量子注意力的层: {sorted(list(attn_indices)) if enable_qattn_all else []}")
        print(f"  - 启用量子MoE的层:   {sorted(list(moe_indices))  if enable_moe_all else []}")

        # ===== 执行替换：仅当某层任一开关打开时，才用 RobertaHybridLayer 包装 =====
        replaced = 0
        for idx in range(L):
            enable_qattn = enable_qattn_all and (idx in attn_indices)
            enable_moe   = enable_moe_all and (idx in moe_indices)

            if not (enable_qattn or enable_moe):
                # 保留原层
                continue

            orig = layers[idx]
            try:
                new_layer = RobertaHybridLayer(
                    original_layer=orig,
                    d_model=d_model,
                    n_heads=n_heads,
                    q_device=self.args.q_device,
                    enable_quantum_attention=enable_qattn,           # ➕ ADDED
                    enable_ffn_moe=enable_moe,                       # ➕ ADDED
                    n_qubits_attention=self.args.n_qubits_attention, # ➕ ADDED
                    n_qubits_ffn=self.args.n_qubits                  # 保持原量子 FFN 比特
                ).to(device)
                layers[idx] = new_layer
                replaced += 1
            except Exception as e:
                print(f"❌ 第{idx}层替换失败：{e}")

        print(f"✅ 成功替换 {replaced}/{L} 层（至少开启了一个量子功能的层）")

    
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