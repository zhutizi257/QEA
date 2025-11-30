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
                 init_bias: float = 2.5):      # 🔧 CHANGED: 更强的初始偏置
        super().__init__()
        self.gate = nn.Linear(d_model, 2)

        # 🔧 CHANGED: 让 gate 起步不破坏原模型——权重置0，只靠 bias 控制起始路由（偏向经典）
        nn.init.zeros_(self.gate.weight)                             # 🔧 CHANGED
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([init_bias, -init_bias]))  # 🔧 CHANGED

        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps

        # 🔧 CHANGED: 移除"强制量子"阶段，统一用软路由 + 温度退火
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
        loss_weight = 0.003  # 🔧 CHANGED: 更小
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
    def __init__(self, d_model, n_qubits, q_device, n_layers=3, dropout_p: float = 0.1):  # 🔧 CHANGED dropout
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

        # ➕ ADDED: 轻微 dropout，减小过拟合
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.GELU(),
            nn.Dropout(dropout_p),             # ➕ ADDED
            nn.Linear(16, d_model)
        )

        # 🔧 CHANGED: 量子增量门控以"零"起步（不破坏预训练）——训练中逐渐学非零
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

        # 🔧 CHANGED: 只输出"增量"，且增量*scale(从0起步)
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
                 temp_start: float = 1.0, temp_end: float = 0.4, anneal_steps: int = 3000, init_bias: float = 2.5):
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

        # 🔧 CHANGED: 经典路径起始权重更大
        self.classical_scale = nn.Parameter(torch.ones(1) * 1.2)  # 🔧 经典路径稍强
        self.quantum_scale = nn.Parameter(torch.ones(1) * 0.8)    # 🔧 量子路径稍弱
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

class RobertaHybridLayer(nn.Module):
    def __init__(self, original_layer, d_model, n_heads,
                 n_qubits_ffn=8, q_device="default.qubit", layer_type="moe"):
        super().__init__()
        self.attention = original_layer.attention
        original_ffn_components = {
            'fc1': original_layer.intermediate.dense,
            'fc2': original_layer.output.dense,
            'activation_fn': original_layer.intermediate.intermediate_act_fn
        }
        self.output_dropout = original_layer.output.dropout
        self.output_layernorm = original_layer.output.LayerNorm

        self.ffn = QuantumMoEFFN(
            original_ffn_components=original_ffn_components,
            d_model=d_model,
            n_qubits=n_qubits_ffn,
            q_device=q_device,
            total_training_steps=200000,
            temp_start=1.0, temp_end=0.4, anneal_steps=3000, init_bias=2.5
        )
        self.layer_type = layer_type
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

    def forward(self, hidden_states, *args, **kwargs):
        """
        🔧 FIX: 完全通过 kwargs 处理参数，避免参数冲突
        """
        # 从 kwargs 中提取参数
        attention_mask = kwargs.get('attention_mask', None)
        head_mask = kwargs.get('head_mask', None)
        output_attentions = kwargs.get('output_attentions', False)
        
        try:
            # 🔧 只传递RoBERTa attention层支持的核心参数
            attn_outputs = self.attention(
                hidden_states,
                attention_mask=attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
            )
        except Exception as e:
            print(f"注意力层调用失败: {e}")
            # 最简化调用
            attn_outputs = self.attention(hidden_states, attention_mask=attention_mask)
        
        attention_output = attn_outputs[0]
        attn_probs = attn_outputs[1] if output_attentions and len(attn_outputs) > 1 else None

        # MoE FFN 处理
        ffn_out, routing_loss, _, _ = self.ffn(attention_output)
        ffn_out = self.output_dropout(ffn_out)
        layer_output = self.output_layernorm(ffn_out + attention_output)
        
        outputs = (layer_output,)
        if output_attentions and attn_probs is not None:
            outputs = outputs + (attn_probs,)
        outputs = outputs + (routing_loss,)
        return outputs

class RobertaPureQuantumLayer(nn.Module):
    def __init__(self, original_layer, d_model, n_heads, n_qubits_ffn=8, q_device="default.qubit"):
        super().__init__()
        self.attention = original_layer.attention
        self.output_dropout = original_layer.output.dropout
        self.output_layernorm = original_layer.output.LayerNorm
        
        self.quantum_ffn = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits_ffn,
            q_device=q_device,
            n_layers=3,
            dropout_p=0.1
        )
        
        self.layer_type = "pure_quantum"
        self.d_model = d_model
        self.n_heads = n_heads
        self.quantum_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden_states, *args, **kwargs):
        """
        🔧 FIX: 完全通过 kwargs 处理参数，避免参数冲突
        """
        # 从 kwargs 中提取参数
        attention_mask = kwargs.get('attention_mask', None)
        head_mask = kwargs.get('head_mask', None)
        output_attentions = kwargs.get('output_attentions', False)
        
        try:
            # 🔧 只传递RoBERTa attention层支持的核心参数
            attn_outputs = self.attention(
                hidden_states,
                attention_mask=attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
            )
        except Exception as e:
            print(f"注意力层调用失败: {e}")
            # 最简化调用
            attn_outputs = self.attention(hidden_states, attention_mask=attention_mask)
        
        attention_output = attn_outputs[0]
        attn_probs = attn_outputs[1] if output_attentions and len(attn_outputs) > 1 else None

        # 纯量子 FFN 处理
        quantum_output = self.quantum_ffn(attention_output) * self.quantum_scale
        quantum_output = self.output_dropout(quantum_output)
        layer_output = self.output_layernorm(quantum_output + attention_output)
        
        outputs = (layer_output,)
        if output_attentions and attn_probs is not None:
            outputs = outputs + (attn_probs,)
        # 纯量子层没有路由损失
        outputs = outputs + (torch.tensor(0.0, device=hidden_states.device),)
        return outputs


@dataclass
class OurArguments(TrainingArguments):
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
    save_final_model: bool = False
    save_checkpoint_steps: int = 50
    save_tokenizer: bool = False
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
    # 🔧 CHANGED: 路由损失权重进一步降低
    moe_routing_loss_weight: float = 0.0003  # 🔧 CHANGED

    # 🔧 针对精简参数的调整
    max_steps: int = 200000                    # 🔧 可能需要更多步数
    train_batch_size: int = 2
    eval_batch_size: int = 2
    learning_rate: float = 3e-5              # 🔧 稍微提高学习率
    weight_decay: float = 0.01               # 🔧 CHANGED
    warmup_ratio: float = 0.1                # 🔧 更长的warmup
    gradient_accumulation_steps: int = 32    # 🔧 保持较大的有效batch

    seq_len: int = 512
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

    # ➕ ADDED: Router 退火 & 初始偏置（偏向经典）
    router_temp_start: float = 1.0          # ➕ ADDED
    router_temp_end: float = 0.4            # ➕ ADDED
    router_anneal_steps: int = 3000         # ➕ ADDED
    router_init_bias: float = 2.5           # 🔧 更强的初始偏置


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
            print("开始对 Roberta 层进行奇偶混合量子改造...")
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
                {k: [f[k] for f in features] 
                for k in features[0] if k in ["input_ids", "attention_mask", "token_type_ids"]},
                padding="longest",
                return_tensors="pt",
            )

            # ✅ 关键：根据任务类型选择标签 dtype
            is_regression = (
                (getattr(self.model.config, "problem_type", None) == "regression") or
                ((self.args.task_name or "").lower() == "stsb") or
                (getattr(self.model.config, "num_labels", None) == 1)
            )
            label_dtype = torch.float if is_regression else torch.long
            batch["labels"] = torch.tensor(labels, dtype=label_dtype)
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

        pbar = tqdm(total=total_opt_steps, desc="Training (混合量子 - 奇偶策略)")
        recent_losses, recent_routing_losses = [], []

        self.model.train()
        optimizer.zero_grad()

        while global_step < total_opt_steps:
            for batch in train_loader:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}

                outputs = self.model(**batch)
                main_loss = outputs.loss / grad_accum  # FIX: 对 loss 进行平均
                routing_loss, layer_info = self._collect_routing_loss_from_layers()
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
                        'Layers': layer_info,  # 显示 "6MoE+6Pure" 这样的信息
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
        self.exp_logger.info("混合量子文本分类训练完成!")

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
        """从两种量子层收集路由损失"""
        routing_loss = torch.tensor(0.0, device=next(self.model.parameters()).device, requires_grad=True)
        moe_layer_count = 0
        quantum_layer_count = 0

        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            print("❌ 未找到 Roberta 层结构")
            return routing_loss, "0层"

        layers = self.model.roberta.encoder.layer

        for layer_idx, layer in enumerate(layers):
            # MoE层：有路由损失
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
                except Exception as e:
                    print(f"获取MoE层{layer_idx}路由损失失败: {e}")
            
            # 纯量子层：无路由损失，但计数
            elif hasattr(layer, 'layer_type') and layer.layer_type == "pure_quantum":
                quantum_layer_count += 1

        if moe_layer_count > 0:
            routing_loss = routing_loss / moe_layer_count
        
        # 在进度条中显示两种层的数量
        layer_info = f"{moe_layer_count}MoE+{quantum_layer_count}Pure"
        return routing_loss, layer_info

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

        # 🔧 FIX: 添加量子投影层关键词！
        trainable_keywords = [
            # 量子组件（两种类型）
            'quantum_expert',      # MoE中的量子专家
            'quantum_ffn',         # 纯量子FFN
            'router',              # MoE路由器
            
            # 🔧 FIX: 量子投影层 - 这是关键！
            'proj_in',             # 经典→量子投影
            'proj_out',            # 量子→经典投影
            
            # 缩放参数
            'scale',               # 各种缩放参数
            'quantum_scale',       # 纯量子层的缩放
            'classical_scale',     # MoE经典专家缩放
            
            # 任务相关（必需）
            'classifier',          # 分类头
            'pooler',              # 池化层
            'qa_outputs',          # QA任务输出层
            
            # 标准化层（重要但轻量）
            'LayerNorm', 'layernorm', 'layer_norm',
            
            # 嵌入层的LayerNorm
            'embeddings.LayerNorm',
        ]

        for name, param in model.named_parameters():
            is_trainable = any(keyword in name for keyword in trainable_keywords)
            param.requires_grad = is_trainable
            
            if is_trainable:
                trainable_count += 1
                quantum_param_count += param.numel()
            else:
                frozen_count += 1
                classical_param_count += param.numel()

        total_params = quantum_param_count + classical_param_count
        trainable_ratio = quantum_param_count / total_params * 100

        print(f"🎯 修正后的混合量子参数配置:")
        print(f"  ✅ 可训练: {quantum_param_count:,} ({trainable_ratio:.1f}%)")  
        print(f"  🔒 冻结: {classical_param_count:,} ({100-trainable_ratio:.1f}%)")
        
        # 🔧 详细统计各类型参数
        print(f"\n📋 可训练参数类型详细统计:")
        param_types = {
            'MoE量子专家': 0, 
            '纯量子FFN': 0,
            '量子投影层': 0,  # 🔧 新增投影层统计
            'MoE路由器': 0, 
            '缩放参数': 0,
            '分类器': 0, 
            'LayerNorm': 0, 
            '其他': 0
        }
        
        for name, p in model.named_parameters():
            if p.requires_grad:
                if 'quantum_expert' in name:
                    param_types['MoE量子专家'] += p.numel()
                elif 'quantum_ffn' in name:
                    param_types['纯量子FFN'] += p.numel()
                elif any(proj in name for proj in ['proj_in', 'proj_out']):  # 🔧 投影层统计
                    param_types['量子投影层'] += p.numel()
                elif 'router' in name:
                    param_types['MoE路由器'] += p.numel()
                elif any(scale_name in name for scale_name in ['scale', 'quantum_scale', 'classical_scale']):
                    param_types['缩放参数'] += p.numel()
                elif any(cls_name in name for cls_name in ['classifier', 'pooler', 'qa_outputs']):
                    param_types['分类器'] += p.numel()
                elif any(ln_name in name for ln_name in ['LayerNorm', 'layernorm', 'layer_norm']):
                    param_types['LayerNorm'] += p.numel()
                else:
                    param_types['其他'] += p.numel()
        
        for ptype, count in param_types.items():
            if count > 0:
                ratio = count / quantum_param_count * 100
                print(f"  - {ptype}: {count:,} ({ratio:.1f}%)")

        # 🔧 显示前15个可训练参数示例（增加数量以确保看到投影层）
        print(f"\n📋 可训练参数示例（前15条）:")
        shown = 0
        for name, p in model.named_parameters():
            if p.requires_grad and shown < 15:
                print(f"  ✅ {name} [{p.numel():,} 参数]")
                shown += 1

        return quantum_param_count, classical_param_count

    def replace_with_hybrid_quantum_moe_layers(self, model):
        print("🔧 replace_with_hybrid_quantum_moe_layers (Roberta) 被调用!")
        print("📋 策略：奇数层=MoE, 偶数层=纯量子")
        
        assert hasattr(model, 'roberta') and hasattr(model.roberta, 'encoder') \
            and hasattr(model.roberta.encoder, 'layer'), "当前替换函数仅支持 Roberta 结构"

        d_model = model.config.hidden_size
        n_heads = model.config.num_attention_heads
        layers = model.roberta.encoder.layer
        total_layers = len(layers)

        print(f"  - Roberta 层数: {total_layers}")
        
        replaced_moe = 0
        replaced_quantum = 0
        device = next(model.parameters()).device

        for idx in range(total_layers):
            orig = layers[idx]
            
            if idx % 2 == 1:  # 🔧 奇数层 -> MoE
                print(f"  🔄 第{idx}层 -> 量子MoE FFN")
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
                    replaced_moe += 1
                except Exception as e:
                    print(f"  ❌ 第{idx}层MoE替换失败：{e}")
                    
            else:  # 🔧 偶数层 -> 纯量子
                print(f"  🟣 第{idx}层 -> 纯量子FFN")
                try:
                    new_layer = RobertaPureQuantumLayer(
                        original_layer=orig,
                        d_model=d_model,
                        n_heads=n_heads,
                        n_qubits_ffn=self.args.n_qubits,
                        q_device=self.args.q_device
                    ).to(device)
                    layers[idx] = new_layer
                    replaced_quantum += 1
                except Exception as e:
                    print(f"  ❌ 第{idx}层纯量子替换失败：{e}")

        print(f"✅ 替换完成:")
        print(f"  - MoE层: {replaced_moe} 个 (奇数层)")
        print(f"  - 纯量子层: {replaced_quantum} 个 (偶数层)")
        print(f"  - 总计: {replaced_moe + replaced_quantum}/{total_layers}")
    
    def debug_model_layers_detailed(self):
        print("\n" + "=" * 80)
        print("🔍 详细模型层调试 (Roberta - 混合量子)")
        print("=" * 80)

        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            print("❌ 未找到 Roberta 层结构")
            return None

        layers = self.model.roberta.encoder.layer
        print(f"✅ 找到 layers: model.roberta.encoder.layer, 层数: {len(layers)}")

        moe_layers = []
        pure_quantum_layers = []
        classical_layers = []
        
        for i, layer in enumerate(layers):
            layer_type = getattr(layer, 'layer_type', 'classical')
            
            if layer_type == "moe":
                emoji = "🔄"
                type_name = "MoE量子"
                moe_layers.append(i)
            elif layer_type == "pure_quantum":
                emoji = "🟣"  
                type_name = "纯量子"
                pure_quantum_layers.append(i)
            else:
                emoji = "🔵"
                type_name = "经典"
                classical_layers.append(i)
                
            print(f"{emoji} 第{i:2d}层: {type_name} ({type(layer).__name__})")
            
            if hasattr(layer, 'attention'):
                print(f"     ✅ attention: {type(layer.attention).__name__}")
            if hasattr(layer, 'ffn'):
                print(f"     ✅ ffn: {type(layer.ffn).__name__}")
            elif hasattr(layer, 'quantum_ffn'):
                print(f"     ✅ quantum_ffn: {type(layer.quantum_ffn).__name__}")

        print(f"\n📊 层类型分布:")
        print(f"  🔄 MoE层 (奇数): {moe_layers}")
        print(f"  🟣 纯量子层 (偶数): {pure_quantum_layers}")  
        print(f"  🔵 经典层: {classical_layers}")
        
        return {
            'layers': layers, 
            'moe_layers': moe_layers,
            'pure_quantum_layers': pure_quantum_layers,
            'classical_layers': classical_layers,
            'total_layers': len(layers)
        }

    def _collect_routing_stats(self):
        stats = {}
        if not (hasattr(self.model, 'roberta') and hasattr(self.model.roberta, 'encoder') and hasattr(self.model.roberta.encoder, 'layer')):
            self.exp_logger.info("无法识别 Roberta 层结构")
            return stats

        layers = self.model.roberta.encoder.layer
        for idx, layer in enumerate(layers):
            layer_type = getattr(layer, 'layer_type', 'classical')
            info = {'layer_index': idx, 'layer_type': layer_type, 'has_moe': False, 'routing_info': None, 'usage_stats': None}
            
            if layer_type == "moe" and hasattr(layer, 'ffn'):
                info['has_moe'] = True
                try:
                    info['routing_info'] = layer.get_routing_info() if hasattr(layer, 'get_routing_info') else None
                    info['usage_stats'] = layer.ffn.get_expert_usage_stats()
                except Exception as e:
                    print(f"收集第{idx}层路由信息失败: {e}")
            elif layer_type == "pure_quantum":
                # 纯量子层没有路由信息，但记录类型
                pass
                
            stats[f'layer_{idx}'] = info
        return stats

    def save_quantum_model(self, save_path, tokenizer=None, save_config=True):
        """保存混合量子模型为Hugging Face格式"""
        import os
        import json
        import torch
        from transformers import AutoConfig

        print(f"🔄 开始保存混合量子模型到: {save_path}")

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
                    "n_qubits": self.args.n_qubits,
                    "q_device": self.args.q_device,
                    "use_quantum_moe": getattr(self.args, 'use_quantum_moe', False),
                    "quantum_strategy": "odd_moe_even_pure",  # 新增：记录混合策略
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

            # 4. 保存训练参数和统计信息
            layer_info = self.debug_model_layers_detailed()
            training_info = {
                "training_args": {
                    "learning_rate": self.args.learning_rate,
                    "max_steps": self.args.max_steps,
                    "train_batch_size": self.args.train_batch_size,
                },
                "model_statistics": self._get_model_statistics(),
                "quantum_layer_info": layer_info
            }

            with open(os.path.join(save_path, "training_info.json"), 'w') as f:
                json.dump(training_info, f, indent=2, default=str)
            print("✅ 训练信息已保存")

            print(f"🎉 混合量子模型保存完成: {save_path}")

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
    layer_info = framework.debug_model_layers_detailed()

    if args.task_type == "cls":
        # ===== 文本分类 =====
        train_ds, eval_ds, test_ds = framework.load_classification_data()
        logger.info("开始混合量子分类训练")
        framework.train_text_classification(train_ds, eval_ds)
        
        # 最终评估，修复collate_fn
        def final_collate_fn(features):
            labels = [f["label"] for f in features]
            batch = framework.tokenizer.pad(
                {k: [f[k] for f in features] 
                for k in features[0] if k in ["input_ids", "attention_mask", "token_type_ids"]},
                padding="longest",
                return_tensors="pt",
            )
            # 根据任务类型选择dtype
            is_regression = (
                (getattr(framework.model.config, "problem_type", None) == "regression") or
                ((args.task_name or "").lower() == "stsb") or
                (getattr(framework.model.config, "num_labels", None) == 1)
            )
            label_dtype = torch.float if is_regression else torch.long
            batch["labels"] = torch.tensor(labels, dtype=label_dtype)
            return batch
        
        metrics = framework.evaluate_text_classification(
            DataLoader(eval_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=final_collate_fn)
        )
        logger.info(f"Final Eval: acc={metrics.get('accuracy', 0):.4f}, f1={metrics.get('f1', 0):.4f}")

        results = {
            'accuracy': metrics.get('accuracy', 0),
            'f1': metrics.get('f1', 0),
        }

        # 参数统计
        total_params = sum(p.numel() for p in framework.model.parameters())
        trainable_params = sum(p.numel() for p in framework.model.parameters() if p.requires_grad)
        results.update({
            '全部参数': total_params,
            '可训练参数': trainable_params,
            '比例(%)': trainable_params / total_params * 100,
            'MoE层数': len(layer_info.get('moe_layers', [])),
            '纯量子层数': len(layer_info.get('pure_quantum_layers', []))
        })
        exp_logger.finalize(results)
        for k, v in results.items():
            logger.info(f"{k}: {v}")

        # 可选：保存
        if args.save_final_model:
            framework.save_quantum_model(args.save_model_path, framework.tokenizer, save_config=True)


if __name__ == "__main__":
    main()
