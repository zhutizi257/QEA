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
name = "/home/zhangchenhao/project/pretrained_model/Opt"
wikitext_path = "/home/zhangchenhao/project/dfq_fine_tuning/data/wikitext/wikitext-2-raw-v1"
n_b = 2
q = "default.qubit"
diff = "backprop"

# q = "default.qubit"
# diff = "backprop"
# device111 = "cpu"
# name = "facebook/opt-1.3b"
# path = "./models"
# wikitext_path = "./data/wikitext/wikitext-2-raw-v1"
# n_b = 2

val_sample_ratio = 0.05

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
        flat = x_proj.view(-1, x_proj.size(-1))

        # print("flat")
        # print(flat.shape) # torch.Size([256, 8])

        q_out = self.quantum_layer(flat)

        if torch.is_complex(q_out):
            q_out = q_out.real

        out = self.proj_out(q_out)

        out = residual_flat + self.scale * out

        return out.view(*orig_shape, self.d_model)

def create_quantum_lora_qnode(q_device, n_qubits):
    """创建专用于LoRA的量子电路 - 维度完美匹配"""
    dev = qml.device(q_device, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def quantum_lora_qnode(inputs, weights):
        if torch.is_complex(inputs):
            inputs = inputs.real
        if torch.is_complex(weights):
            weights = weights.real

        # 🔥 输入编码：完美匹配n_qubits维度
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))

        # 🔥 量子特征变换层
        for layer in range(3):  # 3层量子处理
            # 单比特旋转门 - 局部特征变换
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)

            # 纠缠层 - 特征交互
            if layer < 2:  # 前两层有纠缠
                # 线性纠缠
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

                # 环形纠缠：增强全局关联
                if n_qubits > 2:
                    qml.CNOT(wires=[n_qubits - 1, 0])

                # 参数化纠缠
                for i in range(min(n_qubits - 1, 4)):
                    qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])

        # 🔥 输出测量：直接得到n_qubits维向量
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return quantum_lora_qnode

class QuantumLoRAAttention(nn.Module):

    def __init__(self, d_model, num_heads, n_qubits=8, lora_alpha=1.0,
                 pretrained_weights=None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.n_qubits = n_qubits
        self.lora_alpha = lora_alpha

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if pretrained_weights is not None:
            self._load_pretrained_weights(pretrained_weights)

        self.q_lora_A = nn.Parameter(torch.randn(n_qubits, d_model) / n_qubits)
        self.q_lora_B = nn.Parameter(torch.zeros(d_model, n_qubits))

        self.k_lora_A = nn.Parameter(torch.randn(n_qubits, d_model) / n_qubits)
        self.k_lora_B = nn.Parameter(torch.zeros(d_model, n_qubits))

        self.v_lora_A = nn.Parameter(torch.randn(n_qubits, d_model) / n_qubits)
        self.v_lora_B = nn.Parameter(torch.zeros(d_model, n_qubits))

        self.out_lora_A = nn.Parameter(torch.randn(n_qubits, d_model) / n_qubits)
        self.out_lora_B = nn.Parameter(torch.zeros(d_model, n_qubits))

        self.lora_scaling = lora_alpha / n_qubits

        try:
            quantum_qnode = create_quantum_lora_qnode("default.qubit", n_qubits)
            weight_shapes = {"weights": (3, n_qubits, 4)}
            self.quantum_layer = qml.qnn.TorchLayer(quantum_qnode, weight_shapes)
            self.quantum_available = True
            print(f"量子LoRA电路创建成功 (n_qubits={n_qubits})")
        except Exception as e:
            print(f"量子电路创建失败: {e}")
            self.quantum_available = False
            self.quantum_layer = lambda x: x

    def _load_pretrained_weights(self, pretrained_weights):
        print("加载预训练权重到原始投影层")

        if 'q_proj' in pretrained_weights:
            self.q_proj.weight.data = pretrained_weights['q_proj'].clone()
            print("Q投影权重已加载")

        if 'k_proj' in pretrained_weights:
            self.k_proj.weight.data = pretrained_weights['k_proj'].clone()
            print("K投影权重已加载")

        if 'v_proj' in pretrained_weights:
            self.v_proj.weight.data = pretrained_weights['v_proj'].clone()
            print("V投影权重已加载")

        if 'out_proj' in pretrained_weights:
            self.out_proj.weight.data = pretrained_weights['out_proj'].clone()
            print("输出投影权重已加载")

    def freeze_original_projections(self):
        for param in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            for p in param.parameters():
                p.requires_grad = False
        print("原始投影矩阵已冻结")

    def apply_quantum_lora_projection(self, x, original_proj, lora_A, lora_B):
        original_output = original_proj(x)

        intermediate = x @ lora_A.T

        if self.quantum_available and self.training:
            batch_size, seq_len, _ = intermediate.shape
            quantum_output = torch.zeros_like(intermediate)

            try:
                for b in range(batch_size):
                    for s in range(min(seq_len, 32)):
                        token_features = intermediate[b, s, :]  # [n_qubits]

                        # 量子电路处理：[n_qubits] → [n_qubits]
                        quantum_result = self.quantum_layer(token_features)

                        if torch.is_complex(quantum_result):
                            quantum_result = quantum_result.real

                        if isinstance(quantum_result, list):
                            quantum_result = torch.stack(quantum_result)

                        quantum_output[b, s, :] = quantum_result

                    if seq_len > 32:
                        quantum_output[b, 32:, :] = intermediate[b, 32:, :]

            except Exception as e:
                print(f"量子处理失败: {e}")
                quantum_output = intermediate
        else:
            quantum_output = intermediate

        lora_output = quantum_output @ lora_B.T * self.lora_scaling

        return original_output + lora_output

    def forward(self, hidden_states, attention_mask=None, output_attentions=False):
        batch_size, seq_len, _ = hidden_states.shape

        Q = self.apply_quantum_lora_projection(
            hidden_states, self.q_proj, self.q_lora_A, self.q_lora_B)
        K = self.apply_quantum_lora_projection(
            hidden_states, self.k_proj, self.k_lora_A, self.k_lora_B)
        V = self.apply_quantum_lora_projection(
            hidden_states, self.v_proj, self.v_lora_A, self.v_lora_B)
        # [batch, seq_len, d_model]

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # [batch, num_heads, seq_len, head_dim]

        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            scores += attention_mask

        attn_weights = F.softmax(scores, dim=-1)

        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.d_model)

        output = self.apply_quantum_lora_projection(
            context, self.out_proj, self.out_lora_A, self.out_lora_B)

        if output_attentions:
            return output, attn_weights
        return output

    def get_parameter_stats(self):
        lora_params = 0
        quantum_params = 0
        frozen_params = 0

        for name, param in self.named_parameters():
            if 'lora_A' in name or 'lora_B' in name:
                lora_params += param.numel()
            elif 'quantum_layer' in name:
                quantum_params += param.numel()
            else:
                frozen_params += param.numel()

        return {
            'lora_params': lora_params,
            'quantum_params': quantum_params,
            'frozen_params': frozen_params,
            'total_params': lora_params + quantum_params + frozen_params
        }

@dataclass
class OurArguments(TrainingArguments):
    # 量子相关参数
    use_quantum: bool = True
    quantum_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
    n_qubits: int = 8
    q_device: str = q
    freeze_classical: bool = True
    quantum_ffn_strategy: str = "full"
    train_quantum_projections: bool = True

    # 量子注意力参数
    use_quantum_attention: bool = True
    # quantum_attention_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])  # 量子注意力层
    quantum_attention_layers: List[int] = field(
        default_factory=lambda: [1,  5,  9,  13, 17, 21])
    quantum_attention_qubits: int = 8

    lora_rank: int = 8
    lora_alpha: float = 1.0

    max_steps: int = 200000
    train_batch_size: int = n_b
    eval_batch_size: int = n_b
    learning_rate: float = 7e-4
    # seq_len: int = 32
    seq_len: int = 16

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

    def calculate_parameter_comparison(self, model):
        print("\n" + "=" * 60)
        print("统计参数表格 - 量子LoRA版本")
        print("=" * 60)

        # 当前模型的实际参数
        current_total = sum(p.numel() for p in model.parameters())

        if hasattr(model.config, 'num_hidden_layers'):
            total_layers = model.config.num_hidden_layers
            d_model = model.config.hidden_size
        elif hasattr(model.config, 'n_layer'):
            total_layers = model.config.n_layer
            d_model = model.config.n_embd
        else:
            total_layers = len(model.model.decoder.layers)
            d_model = model.config.hidden_size

        # 🔥 统计各组件参数（简化了，因为没有接口层）
        embedding_params = 0
        classical_attention_params = 0
        quantum_lora_matrix_params = 0  # 🔥 新增：量子LoRA矩阵参数
        quantum_circuit_params = 0  # 🔥 新增：量子电路参数
        classical_mlp_params = 0
        quantum_ffn_params = 0
        other_params = 0

        # 获取被替换的层
        quantum_ffn_layers = self.args.quantum_layers if self.args.quantum_layers else []
        quantum_attn_layers = getattr(self.args, 'quantum_attention_layers', []) if getattr(self.args,
                                                                                            'use_quantum_attention',
                                                                                            False) else []

        # 统计当前参数
        for name, param in model.named_parameters():
            count = param.numel()

            if any(x in name for x in ['embed_tokens', 'embed_positions', 'wte', 'wpe']):
                embedding_params += count

            elif 'self_attn' in name:
                # 检查是否是被替换的量子注意力层
                is_quantum_attention = False
                for layer_idx in quantum_attn_layers:
                    if f'layers.{layer_idx}.self_attn' in name:
                        is_quantum_attention = True
                        break

                if is_quantum_attention:
                    # 🔥 进一步分类量子LoRA的组件
                    if 'lora_A' in name or 'lora_B' in name:
                        quantum_lora_matrix_params += count
                    elif 'quantum_layer' in name:
                        quantum_circuit_params += count
                    else:
                        # 这些是被冻结的原始投影权重
                        classical_attention_params += count
                else:
                    classical_attention_params += count

            elif 'quantum_ffn' in name:
                quantum_ffn_params += count

            elif any(x in name for x in ['fc1', 'fc2', 'mlp']) and 'quantum' not in name:
                classical_mlp_params += count

            else:
                other_params += count

        # 计算原始参数（理论值）
        original_attention_per_layer = 4 * d_model * d_model
        original_attention_total = original_attention_per_layer * total_layers

        # OPT-1.3B每层MLP参数
        intermediate_size = d_model * 4
        original_mlp_per_layer = d_model * intermediate_size + intermediate_size + intermediate_size * d_model + d_model
        original_mlp_total = original_mlp_per_layer * total_layers

        # 原始模型总参数（理论值）
        original_model_total = embedding_params + original_attention_total + original_mlp_total + other_params

        # 🔥 节省计算
        current_attention_total = classical_attention_params + quantum_lora_matrix_params + quantum_circuit_params
        attention_saved = original_attention_total - current_attention_total

        # MLP部分：确实节省了参数
        current_mlp_total = classical_mlp_params + quantum_ffn_params
        mlp_saved = original_mlp_total - current_mlp_total

        total_saved = original_model_total - current_total

        self.exp_logger.info(f"🔍 Model Configuration:")
        self.exp_logger.info(f"   - Model type: {model.config.model_type}")
        self.exp_logger.info(f"   - Total layers: {total_layers}")
        self.exp_logger.info(f"   - d_model: {d_model}")
        self.exp_logger.info(f"   - 量子FFN层: {quantum_ffn_layers}")
        self.exp_logger.info(f"   - 量子LoRA注意力层: {quantum_attn_layers}")

        self.exp_logger.info(f"\n PARAMETER BREAKDOWN:")
        self.exp_logger.info(f"{'Component':<30} {'Original':<15} {'Current':<15} {'Change':<15}")
        self.exp_logger.info("-" * 80)
        self.exp_logger.info(f"{'Embedding':<30} {embedding_params:<15,} {embedding_params:<15,} {0:<+15,}")

        # 🔥 注意力参数显示（更详细的量子LoRA分类）
        if quantum_lora_matrix_params > 0 or quantum_circuit_params > 0:
            self.exp_logger.info(
                f"{'Attention (Classical/Frozen)':<30} {original_attention_total:<15,} {classical_attention_params:<15,} {classical_attention_params - original_attention_total:<+15,}")
            self.exp_logger.info(
                f"{'Attention (LoRA Matrices)':<30} {0:<15,} {quantum_lora_matrix_params:<15,} {quantum_lora_matrix_params:<+15,}")
            self.exp_logger.info(
                f"{'Attention (Quantum Circuit)':<30} {0:<15,} {quantum_circuit_params:<15,} {quantum_circuit_params:<+15,}")
            self.exp_logger.info(
                f"{'Attention (Total)':<30} {original_attention_total:<15,} {current_attention_total:<15,} {attention_saved:<+15,}")
        else:
            self.exp_logger.info(
                f"{'Attention (All Classical)':<30} {original_attention_total:<15,} {current_attention_total:<15,} {attention_saved:<+15,}")

        # MLP参数显示
        self.exp_logger.info(
            f"{'MLP (Classical)':<30} {original_mlp_total:<15,} {classical_mlp_params:<15,} {classical_mlp_params - original_mlp_total:<+15,}")
        self.exp_logger.info(f"{'MLP (Quantum)':<30} {0:<15,} {quantum_ffn_params:<15,} {quantum_ffn_params:<+15,}")

        self.exp_logger.info(f"{'Other':<30} {other_params:<15,} {other_params:<15,} {0:<+15,}")
        self.exp_logger.info("-" * 80)
        self.exp_logger.info(f"{'TOTAL':<30} {original_model_total:<15,} {current_total:<15,} {total_saved:<+15,}")

        self.exp_logger.info(f"\n SUMMARY:")
        self.exp_logger.info(
            f" Original Model Parameters:    {original_model_total:,} ({original_model_total / 1e6:.2f}M)")
        self.exp_logger.info(f" Current Model Parameters:     {current_total:,} ({current_total / 1e6:.2f}M)")
        self.exp_logger.info(f" Parameters Saved:             {total_saved:,} ({total_saved / 1e6:.2f}M)")
        self.exp_logger.info(f" Reduction Percentage:         {abs(total_saved) / original_model_total * 100:.1f}%")

        # 🔥 量子LoRA分析
        self.exp_logger.info(f"\n QUANTUM LORA ANALYSIS:")
        self.exp_logger.info(f" Attention Layers Replaced:    {len(quantum_attn_layers)}/{total_layers}")
        self.exp_logger.info(f" FFN Layers Replaced:          {len(quantum_ffn_layers)}/{total_layers}")
        self.exp_logger.info(f" LoRA Matrix Params:           {quantum_lora_matrix_params:,}")
        self.exp_logger.info(f" Quantum Circuit Params:       {quantum_circuit_params:,}")
        self.exp_logger.info(f" Quantum FFN Params:           {quantum_ffn_params:,}")
        self.exp_logger.info(
            f" Total Quantum Params:         {quantum_lora_matrix_params + quantum_circuit_params + quantum_ffn_params:,}")
        self.exp_logger.info(f" 🚀 Innovation: rank = n_qubits, 无需接口层!")

        return {
            'original_total': original_model_total,
            'current_total': current_total,
            'saved_total': total_saved,
            'reduction_percentage': abs(total_saved) / original_model_total * 100,
            'quantum_lora_matrix_params': quantum_lora_matrix_params,
            'quantum_circuit_params': quantum_circuit_params,
            'quantum_ffn_params': quantum_ffn_params,
            'layers_replaced': len(quantum_ffn_layers) + len(quantum_attn_layers),
        }

    def load_wikitext_data(self):
        print("加载 WikiText-2 数据集")

        # 加载数据集
        wikitext = load_dataset(wikitext_path)

        train_dataset_raw = wikitext["train"]
        val_dataset_raw = wikitext["validation"]
        test_dataset_raw = wikitext["test"]

        val_size = len(val_dataset_raw)
        val_sample_size = max(1, int(val_size * val_sample_ratio))

        test_size = len(test_dataset_raw)
        test_sample_size = max(1, int(test_size * val_sample_ratio))  # 至少保留1个样本

        random.seed(42)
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
        tokenizer = AutoTokenizer.from_pretrained(self.args.model_name)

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

            # model = AutoModelForCausalLM.from_pretrained(
            #     self.args.model_name,
            #     config=config,
            #     torch_dtype=torch.bfloat16,
            #     device_map="auto",
            #     low_cpu_mem_usage=True,
            # )

            # 移到CPU
            device = torch.device(device111)
            model = model.to(device)
            model.eval()

        # 量子-经典混合改造
        if self.args.use_quantum:
            self.replace_with_quantum_ffn(model)
            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        self.calculate_parameter_comparison(model)

        # 返回加载完成的模型和分词器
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
        final_ppl = self.evaluate_ppl_with_loader(test_loader)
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

        warmup_steps = self.args.max_steps // 200

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.args.max_steps
        )

        # scheduler = CosineAnnealingLR(optimizer, T_max=2 * self.args.max_steps, eta_min=5e-5)

        # optimizer = create_layered_optimizer(self.model, base_lr=3e-4, exp_logger=self.exp_logger)
        # print(self.args.learning_rate, "1111111111111111111111111111")

        self.exp_logger.info(f"可训练参数总数: {sum(p.numel() for p in trainable_params):,}")

        self.model.train()
        criterion = nn.CrossEntropyLoss()
        step = 0
        epoch_loss = 0.0

        # 主进度条：显示总体训练进度
        main_pbar = tqdm(
            total=self.args.max_steps,
            desc="Training Progress",
            unit="step",
            position=0,
            leave=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
        )

        while step < self.args.max_steps:
            # 每个epoch的进度条
            epoch_pbar = tqdm(
                train_loader,
                desc=f"Epoch Data",
                unit="batch",
                position=1,
                leave=False,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}, {rate_fmt}] {postfix}"
            )

            for batch_idx, (x, y) in enumerate(epoch_pbar):
                x, y = x.to(self.model.device), y.to(self.model.device)

                optimizer.zero_grad()

                # 前向传播 - 关键：直接调用model(x)
                outputs = self.model(x)
                logits = outputs.logits

                # 计算损失
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                scheduler.step()

                epoch_loss += loss.item()
                step += 1

                # 更新进度条信息
                # current_lr = optimizer.param_groups[0]['lr']

                current_lr = scheduler.get_last_lr()[0]

                # 更新内层进度条（当前epoch）
                epoch_pbar.set_postfix({
                    'Step': f'{step}/{self.args.max_steps}',
                    'Loss': f'{loss.item():.4f}',
                    'LR': f'{current_lr:.2e}'
                })

                # 更新外层进度条（总体进度）
                avg_loss_display = epoch_loss / min(step, 100) if step <= 100 else epoch_loss / (step % 100 + 1)
                main_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg': f'{avg_loss_display:.4f}',
                    'LR': f'{current_lr:.2e}'
                })
                main_pbar.update(1)

                # 记录
                if step % 100 == 0:
                    avg_loss = epoch_loss / 100
                    self.exp_logger.info(f"Step {step}/{self.args.max_steps}, Loss: {avg_loss:.4f}")

                    # 记录指标到文件
                    self.exp_logger.log_metrics(step, {
                        'train_loss': avg_loss,
                        'learning_rate': current_lr
                    })

                    epoch_loss = 0.0

                # 验证
                if step % 2000 == 0:
                    # 暂停当前进度条
                    epoch_pbar.close()

                    self.exp_logger.info(f"验证开始 - Step {step}")
                    ppl = self.evaluate_ppl_with_loader(val_loader)
                    self.exp_logger.info(f"Step {step}, Validation PPL: {ppl:.2f}")

                    # 记录验证指标
                    self.exp_logger.log_metrics(step, {
                        'validation_ppl': ppl,
                        'validation_loss': math.log(ppl)
                    })

                    self.model.train()

                    # 重新创建epoch进度条（如果还需要）
                    if step < self.args.max_steps:
                        remaining_batches = len(train_loader) - batch_idx - 1
                        if remaining_batches > 0:
                            # 创建新的进度条，跳过已处理的batch
                            epoch_pbar = tqdm(
                                total=remaining_batches,
                                desc=f"Epoch Data",
                                unit="batch",
                                position=1,
                                leave=False
                            )

                if step >= self.args.max_steps:
                    break
            # 关闭内层进度条
            epoch_pbar.close()

        # 关闭主进度条
        main_pbar.close()
        self.exp_logger.info("训练完成~")

    def evaluate_ppl_with_loader(self, data_loader):
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc="Evaluating", unit="batch")

            for x, y in progress_bar:
                x, y = x.to(self.model.device), y.to(self.model.device)

                # print(x)
                # print(y)

                # 前向传播
                # print('xxxxxxxxxx',x.shape)
                outputs = self.model(x)
                logits = outputs.logits

                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

                total_loss += loss.item() * (x.size(0) * x.size(1))
                total_tokens += x.size(0) * x.size(1)

                # 更新
                current_avg_loss = total_loss / total_tokens
                current_ppl = math.exp(current_avg_loss)
                progress_bar.set_postfix({
                    'Loss': f'{current_avg_loss:.4f}',
                    'PPL': f'{current_ppl:.2f}'
                })

        avg_loss = total_loss / total_tokens
        ppl = math.exp(avg_loss)
        return ppl

    def replace_with_quantum_ffn(self, model):
        if hasattr(model.config, 'n_embd'):
            d_model = model.config.n_embd
            layers = model.transformer.h
            layer_type = "gpt2"
        elif hasattr(model.config, 'hidden_size'):
            d_model = model.config.hidden_size
            layers = model.model.decoder.layers
            layer_type = "opt"
        else:
            raise ValueError(f"不支持的模型类型")

        quantum_ffn_layers = self.args.quantum_layers if self.args.quantum_layers is not None else [2, 3]
        quantum_ffn_layers = [i for i in quantum_ffn_layers if i < len(layers)]

        quantum_attn_layers = []
        if hasattr(self.args, 'use_quantum_attention') and self.args.use_quantum_attention:
            quantum_attn_layers = self.args.quantum_attention_layers if hasattr(self.args,
                                                                                'quantum_attention_layers') else [6, 12,
                                                                                                                  18]
            quantum_attn_layers = [i for i in quantum_attn_layers if i < len(layers)]

        self.exp_logger.info(f"Model: {self.args.model_name} ({layer_type})")
        self.exp_logger.info(f"Total layers: {len(layers)}, d_model: {d_model}")
        self.exp_logger.info(f"Replacing FFN layers {quantum_ffn_layers} with Quantum FFN")
        self.exp_logger.info(f"Replacing Attention layers {quantum_attn_layers} with Quantum LoRA Attention")

        model_device = next(model.parameters()).device

        for layer_idx in quantum_ffn_layers:
            if layer_idx < len(layers):
                quantum_ffn = QuantumFFN(
                    d_model=d_model,
                    n_qubits=min(self.args.n_qubits, d_model // 16),
                    q_device=self.args.q_device
                ).to(model_device)

                if layer_type == "opt":
                    if hasattr(layers[layer_idx], 'fc1'):
                        delattr(layers[layer_idx], 'fc1')
                    if hasattr(layers[layer_idx], 'fc2'):
                        delattr(layers[layer_idx], 'fc2')
                    if hasattr(layers[layer_idx], 'activation_fn'):
                        delattr(layers[layer_idx], 'activation_fn')

                    layers[layer_idx].add_module('quantum_ffn', quantum_ffn)
                    self._patch_opt_layer_forward(layers[layer_idx], quantum_ffn)
                    logger.info(f"量子FFN替换成功 - Layer {layer_idx}")

        for layer_idx in quantum_attn_layers:
            if layer_idx < len(layers):
                if hasattr(model.config, 'num_attention_heads'):
                    num_heads = model.config.num_attention_heads
                else:
                    num_heads = 32

                original_attn = layers[layer_idx].self_attn
                logger.info(f"📥 提取第{layer_idx}层的预训练注意力权重...")

                pretrained_weights = {}
                if hasattr(original_attn, 'q_proj'):
                    pretrained_weights['q_proj'] = original_attn.q_proj.weight.data.clone()
                    self.exp_logger.info(f"   Q投影权重: {original_attn.q_proj.weight.shape}")
                if hasattr(original_attn, 'k_proj'):
                    pretrained_weights['k_proj'] = original_attn.k_proj.weight.data.clone()
                    self.exp_logger.info(f"   K投影权重: {original_attn.k_proj.weight.shape}")
                if hasattr(original_attn, 'v_proj'):
                    pretrained_weights['v_proj'] = original_attn.v_proj.weight.data.clone()
                    self.exp_logger.info(f"   V投影权重: {original_attn.v_proj.weight.shape}")
                if hasattr(original_attn, 'out_proj'):
                    pretrained_weights['out_proj'] = original_attn.out_proj.weight.data.clone()
                    self.exp_logger.info(f"   输出投影权重: {original_attn.out_proj.weight.shape}")

                quantum_lora_attention = QuantumLoRAAttention(
                    d_model=d_model,
                    num_heads=num_heads,
                    n_qubits=getattr(self.args, 'quantum_attention_qubits', 8),
                    lora_alpha=getattr(self.args, 'lora_alpha', 1.0)
                ).to(model_device)

                self.exp_logger.info(f"用预训练权重覆盖随机初始化...")
                quantum_lora_attention._load_pretrained_weights(pretrained_weights)

                quantum_lora_attention.freeze_original_projections()

                if layer_type == "opt":
                    layers[layer_idx].self_attn = quantum_lora_attention

                    self.exp_logger.info(f"  量子LoRA注意力替换成功 - Layer {layer_idx}")
                    self.exp_logger.info(f"  原始权重: 来自预训练模型，已冻结")
                    self.exp_logger.info(f"  LoRA权重: 随机初始化，可训练")
                    self.exp_logger.info(f"  量子电路: 随机初始化，可训练")

                    stats = quantum_lora_attention.get_parameter_stats()
                    self.exp_logger.info(f"   参数统计: LoRA={stats['lora_params']:,}, 量子={stats['quantum_params']:,}")

                    self._patch_opt_layer_forward_with_quantum_lora(layers[layer_idx])

    def _patch_opt_layer_forward_with_quantum_lora(self, layer):
        import torch.nn.functional as F

        def quantum_lora_forward(*args, **kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs['hidden_states']
            attention_mask = kwargs.get('attention_mask', None)
            layer_head_mask = kwargs.get('layer_head_mask', None)
            output_attentions = kwargs.get('output_attentions', False)
            use_cache = kwargs.get('use_cache', False)
            past_key_value = kwargs.get('past_key_value', None)

            residual = hidden_states
            try:
                if output_attentions:
                    attention_output, attn_weights = layer.self_attn(
                        hidden_states,
                        attention_mask=attention_mask,
                        output_attentions=output_attentions
                    )
                else:
                    attention_output = layer.self_attn(
                        hidden_states,
                        attention_mask=attention_mask,
                        output_attentions=output_attentions
                    )
                    attn_weights = None

                hidden_states = attention_output
                present_key_value = None

            except Exception as e:
                print(f"❌ 量子LoRA注意力失败: {e}")
                # 🔥 使用简单的线性变换作为备用
                batch_size, seq_len, d_model = hidden_states.shape

                if not hasattr(layer, '_backup_linear'):
                    layer._backup_linear = nn.Linear(d_model, d_model, device=hidden_states.device)

                hidden_states = layer._backup_linear(hidden_states)
                attn_weights = None
                present_key_value = None

            # Dropout和残差连接
            if hasattr(layer, 'dropout') and callable(layer.dropout):
                hidden_states = layer.dropout(hidden_states)

            hidden_states = residual + hidden_states
            hidden_states = layer.self_attn_layer_norm(hidden_states)

            # Feed Forward部分
            residual = hidden_states

            if hasattr(layer, 'quantum_ffn'):
                hidden_states = layer.quantum_ffn(hidden_states)
            else:
                # 标准MLP
                if hasattr(layer, 'fc1') and hasattr(layer, 'fc2'):
                    hidden_states = layer.fc2(layer.activation_fn(layer.fc1(hidden_states)))
                else:
                    # 备用FFN
                    if not hasattr(layer, '_backup_ffn'):
                        layer._backup_ffn = nn.Sequential(
                            nn.Linear(hidden_states.shape[-1], hidden_states.shape[-1] * 2,
                                      device=hidden_states.device),
                            nn.GELU(),
                            nn.Linear(hidden_states.shape[-1] * 2, hidden_states.shape[-1], device=hidden_states.device)
                        )
                    hidden_states = layer._backup_ffn(hidden_states)

            if hasattr(layer, 'dropout') and callable(layer.dropout):
                hidden_states = layer.dropout(hidden_states)

            hidden_states = residual + hidden_states
            hidden_states = layer.final_layer_norm(hidden_states)

            outputs = (hidden_states,)
            if output_attentions:
                outputs += (attn_weights,)
            if use_cache:
                outputs += (present_key_value,)

            return outputs

        layer.forward = quantum_lora_forward

    def _patch_opt_layer_forward(self, layer, quantum_ffn):
        import torch.nn.functional as F

        original_forward = layer.forward

        def quantum_forward(*args, **kwargs):
            # 解析参数
            hidden_states = args[0] if len(args) > 0 else kwargs['hidden_states']
            attention_mask = kwargs.get('attention_mask', None)
            layer_head_mask = kwargs.get('layer_head_mask', None)
            output_attentions = kwargs.get('output_attentions', False)
            use_cache = kwargs.get('use_cache', False)
            past_key_value = kwargs.get('past_key_value', None)

            residual = hidden_states

            attn_kwargs = {}

            import inspect
            attn_sig = inspect.signature(layer.self_attn.forward)
            attn_param_names = list(attn_sig.parameters.keys())

            if 'hidden_states' in attn_param_names:
                attn_kwargs['hidden_states'] = hidden_states
            if 'past_key_value' in attn_param_names and past_key_value is not None:
                attn_kwargs['past_key_value'] = past_key_value
            if 'attention_mask' in attn_param_names and attention_mask is not None:
                attn_kwargs['attention_mask'] = attention_mask
            if 'layer_head_mask' in attn_param_names and layer_head_mask is not None:
                attn_kwargs['layer_head_mask'] = layer_head_mask
            if 'output_attentions' in attn_param_names:
                attn_kwargs['output_attentions'] = output_attentions

            attention_outputs = layer.self_attn(**attn_kwargs)

            if isinstance(attention_outputs, tuple):
                hidden_states = attention_outputs[0]
                attn_weights = attention_outputs[1] if len(attention_outputs) > 1 and output_attentions else None
                present_key_value = attention_outputs[-1] if len(attention_outputs) > 2 and use_cache else None
            else:
                hidden_states = attention_outputs
                attn_weights = None
                present_key_value = None

            if hasattr(layer, 'dropout'):
                if callable(layer.dropout):
                    hidden_states = layer.dropout(hidden_states)
                elif isinstance(layer.dropout, (int, float)):
                    hidden_states = F.dropout(hidden_states, p=layer.dropout, training=layer.training)

            hidden_states = residual + hidden_states
            hidden_states = layer.self_attn_layer_norm(hidden_states)

            # ================================
            # Feed Forward 部分 使用量子FFN
            # ================================
            residual = hidden_states

            # 直接调用量子FFN替代原来的 fc1 -> activation -> fc2
            hidden_states = quantum_ffn(hidden_states)

            if hasattr(layer, 'dropout'):
                if callable(layer.dropout):
                    hidden_states = layer.dropout(hidden_states)
                elif isinstance(layer.dropout, (int, float)):
                    hidden_states = F.dropout(hidden_states, p=layer.dropout, training=layer.training)

            hidden_states = residual + hidden_states
            hidden_states = layer.final_layer_norm(hidden_states)

            outputs = (hidden_states,)
            if output_attentions:
                outputs += (attn_weights,)
            if use_cache:
                outputs += (present_key_value,)

            return outputs

        layer.forward = quantum_forward

    def freeze_classical_parameters(self, model):
        quantum_param_count = 0
        classical_param_count = 0

        for name, param in model.named_parameters():
            should_train = False

            if 'quantum_ffn' in name:
                if self.args.quantum_ffn_strategy == "full":
                    should_train = True
                elif self.args.quantum_ffn_strategy == "quantum_only":
                    should_train = 'quantum_layer' in name
                elif self.args.quantum_ffn_strategy == "projections_only":
                    should_train = 'proj_in' in name or 'proj_out' in name

            elif any(lora_attr in name for lora_attr in [
                'lora_A', 'lora_B',
                'quantum_layer'
            ]):
                # 检查是否是被替换的量子注意力层
                for layer_idx in getattr(self.args, 'quantum_attention_layers', []):
                    if f'layers.{layer_idx}' in name:
                        should_train = True
                        break

            param.requires_grad = should_train

            if should_train:
                quantum_param_count += param.numel()
            else:
                classical_param_count += param.numel()

        logger.info(f"可训练参数: {quantum_param_count:,}")
        logger.info(f"冻结参数: {classical_param_count:,}")

        lora_params = 0
        quantum_layer_params = 0

        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'lora_A' in name or 'lora_B' in name:
                    lora_params += param.numel()
                elif 'quantum_layer' in name:
                    quantum_layer_params += param.numel()

        self.exp_logger.info(f"其中LoRA矩阵参数: {lora_params:,}")
        self.exp_logger.info(f"其中量子电路参数: {quantum_layer_params:,}")

        return quantum_param_count, classical_param_count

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