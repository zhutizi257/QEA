# 在3.1.1的基础上改的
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

# q = "lightning.gpu"
# diff = "parameter-shift"

device111 = "cpu"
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

# def create_qnode(q_device, n_qubits, n_layers=3):
#     dev = qml.device(q, wires=n_qubits)
#
#     @qml.qnode(dev, interface="torch", diff_method=diff)
#     def qffn_qnode(inputs, weights):
#         if torch.is_complex(inputs):
#             inputs = inputs.real
#         if torch.is_complex(weights):
#             weights = weights.real
#
#         print("inputs")
#         print(inputs.shape)
#         qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
#         print("inputs")
#         print(inputs.shape)
#
#
#         for layer in range(n_layers):
#             for i in range(n_qubits):
#                 # ！！！！！！！！！！！！！！！！
#                 qml.RY(inputs[0][i], wires=i)
#                 qml.RX(weights[layer, i, 0], wires=i)
#                 qml.RY(weights[layer, i, 1], wires=i)
#                 qml.RZ(weights[layer, i, 2], wires=i)
#
#             if layer % 2 == 0:
#                 for i in range(n_qubits - 1):
#                     qml.CNOT(wires=[i, i + 1])
#             else:
#                 for i in range(n_qubits):
#                     qml.CNOT(wires=[i, (i + 1) % n_qubits])
#
#                 for i in range(min(3, n_qubits - 1)):
#                     qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])
#
#         return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
#
#     return qffn_qnode
#
#
# class QuantumFFN(nn.Module):
#     def __init__(self, d_model, n_qubits, q_device="default.qubit", enable_gpu_quantum=True, enable_distillation=False):
#         super().__init__()
#         self.d_model = d_model
#         self.n_qubits = n_qubits
#         self.q_device = q_device
#         self.enable_distillation = enable_distillation
#
#         self.proj_in = nn.Linear(d_model, n_qubits)
#         self.proj_out = nn.Linear(n_qubits, d_model)
#
#         # self.quantum_layer = self._create_quantum_layer()
#
#         qnode = create_qnode(q_device, n_qubits, 3)
#         weight_shapes = {"weights": (3, n_qubits, 6)}
#
#         # qnode = self._create_quantum_layer()
#         # weight_shapes = {"weights": (8, 6)}
#         self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
#
#         for param in self.quantum_layer.parameters():
#             param.requires_grad = True
#
#         if enable_distillation:
#             # self.quantum_analyzer = self._create_quantum_analyzer()
#             qnode1 = self._create_quantum_analyzer()
#             weight_shapes = {"weights": (8, 6)}
#             self.quantum_analyzer = qml.qnn.TorchLayer(qnode1, weight_shapes)
#
#     def _create_quantum_layer(self):
#
#         dev = qml.device(q, wires=self.n_qubits)
#
#         @qml.qnode(dev, interface="torch", diff_method=diff)
#         def quantum_circuit(inputs, weights):
#
#             print("inputs")
#             print(inputs.shape)
#
#             if torch.is_complex(inputs):
#                 inputs = inputs.real
#             if torch.is_complex(weights):
#                 weights = weights.real
#
#             # for i in range(self.n_qubits):
#             #     qml.RY(inputs[0][i], wires=i)
#
#             qml.templates.AngleEmbedding(inputs, wires=range(self.n_qubits))
#
#             for i in range(self.n_qubits):
#                 qml.RY(weights[i, 0], wires=i)
#                 qml.RX(weights[i, 1], wires=i)
#                 qml.RZ(weights[i, 2], wires=i)
#
#             for i in range(self.n_qubits):
#                 qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
#             print(1)
#             for i in range(self.n_qubits):
#                 qml.Rot(weights[i, 3], weights[i, 4], weights[i, 5], wires=i)
#             print(2)
#
#             print("qml.expval(qml.PauliZ(i))")
#             print([qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)])
#             # sys.exit()
#             return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
#
#         weight_shapes = {"weights": (self.n_qubits, 6)}
#         return qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
#
#     def _create_quantum_analyzer(self):
#         dev = qml.device(q, wires=self.n_qubits)
#
#         @qml.qnode(dev, interface="torch", diff_method=diff)
#         def quantum_analyzer(inputs, weights):
#
#             if torch.is_complex(inputs):
#                 inputs = inputs.real
#             if torch.is_complex(weights):
#                 weights = weights.real
#
#             # for i in range(self.n_qubits):
#             #     qml.RY(inputs[0][i], wires=i)
#
#             for i in range(self.n_qubits):
#                 qml.RY(weights[i, 0], wires=i)
#                 qml.RX(weights[i, 1], wires=i)
#                 qml.RZ(weights[i, 2], wires=i)
#
#             for i in range(self.n_qubits):
#                 qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
#
#             for i in range(self.n_qubits):
#                 qml.Rot(weights[i, 3], weights[i, 4], weights[i, 5], wires=i)
#
#             z_measurements = [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
#             x_measurements = [qml.expval(qml.PauliX(i)) for i in range(self.n_qubits)]
#
#             correlations = []
#             for i in range(min(self.n_qubits - 1, 3)):
#                 correlations.append(qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % self.n_qubits)))
#
#             return z_measurements, x_measurements, correlations
#
#         return quantum_analyzer
#
#     def forward(self, x, return_distillation_info=False):
#         orig_shape = x.shape[:-1]
#
#         x_proj = self.proj_in(x)
#
#         flat_x = x_proj.view(-1, self.n_qubits)
#         print("flat_x.shape",flat_x.shape)
#
#         q_out = self.quantum_layer(flat_x)
#
#         print("qout",q_out.shape)
#         if torch.is_complex(q_out):
#             q_out = q_out.real
#
#         out = self.proj_out(q_out)
#         final_output = out.view(*orig_shape, self.d_model)
#
#         if return_distillation_info and self.enable_distillation:
#             weights = None
#             for name, param in self.quantum_layer.named_parameters():
#                 if 'weights' in name:
#                     weights = param
#                     break
#
#             if weights is None:
#                 weights = torch.randn(self.n_qubits, 6, device=x.device)
#             print("weights",weights)
#             # assert 0
#             batch_size = flat_x.shape[0]
#             sample_size = min(batch_size, 8)
#
#             quantum_info = {
#                 'proj_in_output': x_proj,
#                 'quantum_output': q_out,
#                 'gate_weights': weights,
#                 'z_measurements': [],
#                 'x_measurements': [],
#                 'correlations': []
#             }
#
#             try:
#                 for i in range(sample_size):
#                     sample_input = flat_x[i:i + 1].squeeze(0)
#                     z_meas, x_meas, corr = self.quantum_analyzer(sample_input, weights)
#                     quantum_info['z_measurements'].append(z_meas)
#                     quantum_info['x_measurements'].append(x_meas)
#                     quantum_info['correlations'].append(corr)
#             except Exception as e:
#                 print(f"警告：量子分析器失败: {e}")
#                 for i in range(sample_size):
#                     quantum_info['z_measurements'].append([torch.tensor(0.0) for _ in range(self.n_qubits)])
#                     quantum_info['x_measurements'].append([torch.tensor(0.0) for _ in range(self.n_qubits)])
#                     quantum_info['correlations'].append([torch.tensor(0.0) for _ in range(min(self.n_qubits - 1, 3))])
#
#             return final_output, quantum_info
#
#         return final_output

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
                    if weights.shape[2] > 3:  # 确保有足够的权重参数
                        qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qffn_qnode

def create_analyzer_qnode(q_device, n_qubits, n_layers=3):
    dev = qml.device(q, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def analyzer_qnode(inputs, weights):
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
                    if weights.shape[2] > 3:
                        qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])

        z_measurements = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        x_measurements = [qml.expval(qml.PauliX(i)) for i in range(n_qubits)]

        correlations = []
        for i in range(min(n_qubits - 1, 3)):
            correlations.append(qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % n_qubits)))

        return z_measurements, x_measurements, correlations

    return analyzer_qnode

class QuantumFFN(nn.Module):
    def __init__(self, d_model, n_qubits, q_device="default.qubit", enable_gpu_quantum=True, enable_distillation=False):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.q_device = q_device
        self.enable_distillation = enable_distillation
        self.n_qubits = n_qubits

        self.proj_in = nn.Linear(d_model, n_qubits)
        self.proj_out = nn.Linear(n_qubits, d_model)

        qnode = create_qnode(q_device, n_qubits, 3)

        weight_shapes = {"weights": (3, n_qubits, 4)}
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)

        for param in self.quantum_layer.parameters():
            param.requires_grad = True

        if enable_distillation:
            analyzer_qnode = create_analyzer_qnode(q_device, n_qubits, 3)  # 相同的层数
            analyzer_weight_shapes = {"weights": (3, n_qubits, 4)}
            self.quantum_analyzer = qml.qnn.TorchLayer(analyzer_qnode, analyzer_weight_shapes)

    def forward(self, x, return_distillation_info=False):
        orig_shape = x.shape[:-1]

        x_proj = self.proj_in(x)
        flat_x = x_proj.view(-1, self.n_qubits)
        print("flat_x.shape:", flat_x.shape)

        q_out = self.quantum_layer(flat_x)

        print("q_out.shape:", q_out.shape)
        if torch.is_complex(q_out):
            q_out = q_out.real

        out = self.proj_out(q_out)
        final_output = out.view(*orig_shape, self.d_model)

        if return_distillation_info and self.enable_distillation:
            main_weights = None
            for name, param in self.quantum_layer.named_parameters():
                if 'weights' in name:
                    main_weights = param
                    break

            if main_weights is None:
                main_weights = torch.randn(3, self.n_qubits, 4, device=x.device)

            print("main_weights shape:", main_weights.shape)

            batch_size = flat_x.shape[0]
            sample_size = min(batch_size, 8)

            quantum_info = {
                'proj_in_output': x_proj,
                'quantum_output': q_out,
                'gate_weights': main_weights,
                'z_measurements': [],
                'x_measurements': [],
                'correlations': []
            }

            try:
                for i in range(sample_size):
                    sample_input = flat_x[i:i + 1].squeeze(0)  # [n_qubits]
                    z_meas, x_meas, corr = self.quantum_analyzer(sample_input, main_weights)
                    quantum_info['z_measurements'].append(z_meas)
                    quantum_info['x_measurements'].append(x_meas)
                    quantum_info['correlations'].append(corr)
            except Exception as e:
                print(f"警告：量子分析器失败: {e}")
                for i in range(sample_size):
                    quantum_info['z_measurements'].append([torch.tensor(0.0) for _ in range(self.n_qubits)])
                    quantum_info['x_measurements'].append([torch.tensor(0.0) for _ in range(self.n_qubits)])
                    quantum_info['correlations'].append([torch.tensor(0.0) for _ in range(min(self.n_qubits - 1, 3))])

            return final_output, quantum_info

        return final_output

class QuantumDistillationLoss(nn.Module):
    def __init__(self, alpha=0.6, beta=0.3, gamma=0.1, temperature=4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.temperature = temperature
        self.n_qubits = 8

        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    def quantum_state_alignment_loss(self, quantum_info, teacher_intermediate):
        if not quantum_info or 'z_measurements' not in quantum_info:
            return torch.tensor(0.0, device=teacher_intermediate.device)

        total_loss = 0.0
        count = 0

        for z_measurements in quantum_info['z_measurements']:
            if len(z_measurements) > 0:
                z_tensor = torch.stack(z_measurements)  # [n_qubits]

                teacher_flat = teacher_intermediate.view(-1)[:self.n_qubits * 10]  # 取更多维度
                teacher_compressed = teacher_flat[:len(z_tensor)]

                if len(teacher_compressed) < len(z_tensor):
                    teacher_compressed = F.pad(teacher_compressed, (0, len(z_tensor) - len(teacher_compressed)))

                teacher_normalized = torch.tanh(teacher_compressed)

                total_loss += self.mse_loss(z_tensor, teacher_normalized)
                count += 1

        return total_loss / max(count, 1)

    def gate_angle_regularization_loss(self, gate_weights):
        if gate_weights is None:
            return torch.tensor(0.0)

        angle_penalty = 0.0
        for i in range(6):
            angles = gate_weights[:, i]
            angle_penalty += torch.mean(torch.relu(torch.abs(angles) - math.pi))

        return angle_penalty

    def quantum_correlation_loss(self, quantum_info):
        if not quantum_info or 'correlations' not in quantum_info:
            return torch.tensor(0.0)

        total_corr_loss = 0.0
        count = 0

        for correlations in quantum_info['correlations']:
            if len(correlations) > 0:
                corr_tensor = torch.stack(correlations)
                target_strength = 0.4
                corr_loss = torch.mean((torch.abs(corr_tensor) - target_strength) ** 2)
                total_corr_loss += corr_loss
                count += 1

        return total_corr_loss / max(count, 1)

    def forward(self, student_logits, teacher_logits, target_labels, quantum_info=None, teacher_intermediate=None):
        device = student_logits.device
        losses = {}

        main_loss = F.cross_entropy(student_logits, target_labels)
        losses['main'] = main_loss

        if teacher_logits is not None:
            soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
            soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
            kd_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)
            losses['kd'] = kd_loss
        else:
            kd_loss = torch.tensor(0.0, device=device)

        quantum_loss = torch.tensor(0.0, device=device)

        if quantum_info is not None:
            if teacher_intermediate is not None:
                state_loss = self.quantum_state_alignment_loss(quantum_info, teacher_intermediate)
                losses['quantum_state'] = state_loss
                quantum_loss += state_loss

            gate_loss = self.gate_angle_regularization_loss(quantum_info.get('gate_weights'))
            losses['gate_reg'] = gate_loss
            quantum_loss += 0.1 * gate_loss

            corr_loss = self.quantum_correlation_loss(quantum_info)
            losses['quantum_corr'] = corr_loss
            quantum_loss += 0.1 * corr_loss

        total_loss = (self.alpha * main_loss +
                      self.beta * kd_loss +
                      self.gamma * quantum_loss)

        losses['total'] = total_loss
        return total_loss, losses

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

    enable_quantum_distillation: bool = True
    distillation_alpha: float = 0.6
    distillation_beta: float = 0.3
    distillation_gamma: float = 0.1
    distillation_temperature: float = 4.0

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

        self.teacher_model = None
        if args.enable_quantum_distillation:
            self.teacher_model = self._create_teacher_model()

        self.model, self.tokenizer = self.load_model()

    def calculate_parameter_comparison(self, model):
        print("\n" + "=" * 60)
        print("统计参数表格")
        print("=" * 60)

        # 当前模型的实际参数
        current_total = sum(p.numel() for p in model.parameters())

        if hasattr(model.config, 'num_hidden_layers'):
            total_layers = model.config.num_hidden_layers  # OPT: 应该是24
            d_model = model.config.hidden_size
        elif hasattr(model.config, 'n_layer'):
            total_layers = model.config.n_layer  # GPT2
            d_model = model.config.n_embd
        else:
            # 兜底：计算实际的层数组
            total_layers = len(model.model.decoder.layers)
            d_model = model.config.hidden_size

        self.exp_logger.info(f"🔍 Model Configuration:")
        self.exp_logger.info(f"   - Model type: {model.config.model_type}")
        self.exp_logger.info(f"   - Config layers: {getattr(model.config, 'num_hidden_layers', 'N/A')}")
        self.exp_logger.info(f"   - Actual layers: {len(model.model.decoder.layers)}")
        self.exp_logger.info(f"   - Using layers: {total_layers}")  # 应该显示24
        self.exp_logger.info(f"   - Model dimension (d_model): {d_model}")

        # 统计各组件参数
        embedding_params = 0
        attention_params = 0
        classical_mlp_params = 0
        quantum_params = 0
        other_params = 0

        # 记录被替换的层
        replaced_layers = self.args.quantum_layers if self.args.quantum_layers else [2, 3]

        # 统计当前参数
        for name, param in model.named_parameters():
            count = param.numel()

            if any(x in name for x in ['embed_tokens', 'embed_positions', 'wte', 'wpe']):  # embedding
                embedding_params += count
            elif any(x in name for x in ['self_attn', 'attn']):  # attention
                attention_params += count
            elif 'quantum_ffn' in name:
                quantum_params += count
            elif any(x in name for x in ['fc1', 'fc2', 'mlp']) and 'quantum' not in name:  # 经典MLP
                classical_mlp_params += count
            else:  # 其他 (LayerNorm等)
                other_params += count

        # 计算原始MLP参数（每层）
        # OPT-1.3B: fc1(2048->8192) + fc2(8192->2048) = 2048*8192 + 8192 + 8192*2048 + 2048
        intermediate_size = d_model * 4  # 通常是4倍
        original_mlp_per_layer = d_model * intermediate_size + intermediate_size + intermediate_size * d_model + d_model

        self.exp_logger.info(f"   - Quantum replaced layers: {replaced_layers}")
        self.exp_logger.info(f"   - Original MLP per layer: {original_mlp_per_layer:,} params")
        self.exp_logger.info(f"   - Intermediate size: {intermediate_size}")

        # 原始MLP总参数 = 所有层都是经典MLP
        original_mlp_total = original_mlp_per_layer * total_layers

        # 当前MLP+量子层总参数
        # 🔧 新增：当前经典MLP参数 = 未被替换的层数 × 每层参数
        remaining_classical_layers = total_layers - len(replaced_layers)  # 24 - 2 = 22
        current_classical_mlp = original_mlp_per_layer * remaining_classical_layers
        # 当前MLP+量子层总参数
        current_mlp_quantum_total = classical_mlp_params + quantum_params

        # 原始模型总参数（理论值）
        original_model_total = embedding_params + attention_params + original_mlp_total + other_params

        # 计算节省的参数
        mlp_saved = original_mlp_total - current_mlp_quantum_total
        total_saved = original_model_total - current_total

        self.exp_logger.info(f"\n PARAMETER BREAKDOWN:")
        self.exp_logger.info(f"{'Component':<20} {'Original':<15} {'Current':<15} {'Saved':<15}")
        self.exp_logger.info("-" * 65)
        self.exp_logger.info(f"{'Embedding':<20} {embedding_params:<15,} {embedding_params:<15,} {0:<15,}")
        self.exp_logger.info(f"{'Attention':<20} {attention_params:<15,} {attention_params:<15,} {0:<15,}")
        self.exp_logger.info(
            f"{'MLP (Classical)':<20} {original_mlp_total:<15,} {classical_mlp_params:<15,} {original_mlp_total - classical_mlp_params:<15,}")
        self.exp_logger.info(f"{'Quantum Layers':<20} {0:<15,} {quantum_params:<15,} {-quantum_params:<15,}")
        self.exp_logger.info(f"{'Other':<20} {other_params:<15,} {other_params:<15,} {0:<15,}")
        self.exp_logger.info("-" * 65)
        self.exp_logger.info(f"{'TOTAL':<20} {original_model_total:<15,} {current_total:<15,} {total_saved:<15,}")

        self.exp_logger.info(f"\n SUMMARY:")
        self.exp_logger.info(
            f" Original Model Parameters:    {original_model_total:,} ({original_model_total / 1e6:.2f}M)")
        self.exp_logger.info(f" Current Model Parameters:     {current_total:,} ({current_total / 1e6:.2f}M)")
        self.exp_logger.info(f" Parameters Saved:             {total_saved:,} ({total_saved / 1e6:.2f}M)")
        self.exp_logger.info(f" Reduction Percentage:         {total_saved / original_model_total * 100:.1f}%")

        self.exp_logger.info(f"\n  QUANTUM EFFICIENCY:")

        # 原始被替换层的MLP参数
        original_replaced_mlp = original_mlp_per_layer * len(replaced_layers)

        # 当前被替换层的总参数（包括量子FFN的经典部分）
        current_replaced_total = 0
        for name, param in model.named_parameters():
            # 统计被替换层的所有参数（包括quantum_ffn的proj_in和proj_out）
            for layer_idx in replaced_layers:
                if f'layers.{layer_idx}.quantum_ffn' in name:
                    current_replaced_total += param.numel()

        self.exp_logger.info(
            f" Original MLP (replaced layers): {original_replaced_mlp:,} ({original_replaced_mlp / 1e6:.2f}M)")
        self.exp_logger.info(
            f" Current Quantum FFN:          {current_replaced_total:,} ({current_replaced_total / 1e6:.4f}M)")
        self.exp_logger.info(f" Pure Quantum Parameters:       {quantum_params:,} params")

        # 修复除零错误
        if current_replaced_total > 0:
            efficiency_gain = original_replaced_mlp / current_replaced_total
            self.exp_logger.info(f" Quantum Efficiency Gain:       {efficiency_gain:.1f}x parameter reduction")
        else:
            self.exp_logger.info(f" Quantum Efficiency Gain:       N/A (current_replaced_total = 0)")

        self.exp_logger.info("=" * 60)

        return {
            'original_total': original_model_total,
            'current_total': current_total,
            'saved_total': total_saved,
            'reduction_percentage': total_saved / original_model_total * 100,
            'quantum_efficiency': efficiency_gain if current_replaced_total > 0 else 0,
            'quantum_params': quantum_params,
            'original_replaced_mlp': original_replaced_mlp,
            'current_replaced_total': current_replaced_total
        }

    def _create_teacher_model(self):
        print("最最最原始经典完整模型")

        config = AutoConfig.from_pretrained(self.args.model_name)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            self.args.model_name,
            config=config,
            torch_dtype=torch.float32,
        )

        device = torch.device(device111)
        teacher_model = teacher_model.to(device)
        teacher_model.eval()

        for param in teacher_model.parameters():
            param.requires_grad = False

        return teacher_model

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

        quantum_layers = self.args.quantum_layers if self.args.quantum_layers is not None else [2, 3]
        quantum_layers = [i for i in quantum_layers if i < len(layers)]

        logger.info(f"Model: {self.args.model_name} ({layer_type})")
        logger.info(f"Total layers: {len(layers)}, d_model: {d_model}")
        logger.info(f"Replacing layers {quantum_layers} with Quantum FFN")

        model_device = next(model.parameters()).device

        for layer_idx in quantum_layers:
            if layer_idx < len(layers):
                quantum_ffn = QuantumFFN(
                    d_model=d_model,
                    n_qubits=min(self.args.n_qubits, d_model // 16),
                    q_device=self.args.q_device,
                    enable_distillation=self.args.enable_quantum_distillation  # 关键：启用蒸馏
                ).to(model_device)

                if layer_type == "opt":
                    if hasattr(layers[layer_idx], 'fc1'):
                        # 删除第一个全连接层
                        delattr(layers[layer_idx], 'fc1')
                    if hasattr(layers[layer_idx], 'fc2'):
                        # 删除第二个全连接层
                        delattr(layers[layer_idx], 'fc2')
                    if hasattr(layers[layer_idx], 'activation_fn'):
                        delattr(layers[layer_idx], 'activation_fn')

                    layers[layer_idx].add_module('quantum_ffn', quantum_ffn)

                    self._patch_opt_layer_forward_with_distillation(layers[layer_idx], quantum_ffn, layer_idx)
                    logger.info(f"Layer {layer_idx} 替换成功，已启用蒸馏支持")

    def _patch_opt_layer_forward_with_distillation(self, layer, quantum_ffn, layer_idx):
        import torch.nn.functional as F

        def quantum_forward_with_distillation(*args, **kwargs):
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
            # 关键修改：支持蒸馏的量子FFN
            # ================================
            residual = hidden_states

            collect_distillation = (hasattr(self.args, 'enable_quantum_distillation') and
                                    self.args.enable_quantum_distillation and
                                    quantum_ffn.training)

            if collect_distillation:
                hidden_states, quantum_info = quantum_ffn(hidden_states, return_distillation_info=True)

                if not hasattr(layer, 'distillation_info'):
                    layer.distillation_info = {}
                layer.distillation_info[f'layer_{layer_idx}'] = quantum_info
            else:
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

        layer.forward = quantum_forward_with_distillation

    def simple_train_wikitext(self):
        train_tokenized, val_tokenized, test_tokenized = self.load_wikitext_data()

        train_dataset, val_dataset, test_dataset = self.create_lm_datasets(
            train_tokenized, val_tokenized, test_tokenized,
            seq_len=self.args.seq_len
        )

        train_loader = DataLoader(train_dataset, batch_size=self.args.train_batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.args.eval_batch_size)
        test_loader = DataLoader(test_dataset, batch_size=self.args.eval_batch_size)

        baseline_ppl = 12000
        logger.info(f"Baseline PPL: {baseline_ppl:.2f}")

        logger.info("Starting quantum distillation training")

        if self.args.enable_quantum_distillation:
            self.train_with_quantum_distillation(train_loader, val_loader)
        else:
            self.train_with_loaders(train_loader, val_loader)  # 原来的训练方法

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

    def train_with_quantum_distillation(self, train_loader, val_loader):
        if self.args.use_quantum and self.args.freeze_classical:
            self.freeze_classical_parameters(self.model)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.args.learning_rate)

        warmup_steps = 100
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.args.max_steps
        )

        distill_criterion = QuantumDistillationLoss(
            alpha=self.args.distillation_alpha,
            beta=self.args.distillation_beta,
            gamma=self.args.distillation_gamma,
            temperature=self.args.distillation_temperature
        )

        self.exp_logger.info(f"可训练参数总数: {sum(p.numel() for p in trainable_params):,}")
        self.exp_logger.info("启用量子蒸馏训练模式")

        self.model.train()
        if self.teacher_model is not None:
            self.teacher_model.eval()

        step = 0
        epoch_loss = 0.0

        main_pbar = tqdm(
            total=self.args.max_steps,
            desc="训练",
            unit="step",
            position=0,
            leave=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
        )

        while step < self.args.max_steps:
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

                # 动态调整蒸馏参数
                if step < 2000:
                    distill_criterion.gamma = 0.05  # 初期量子蒸馏权重小
                    distill_criterion.temperature = 6.0
                elif step < 5000:
                    distill_criterion.gamma = 0.1  # 中期标准权重
                    distill_criterion.temperature = 4.0
                else:
                    distill_criterion.gamma = 0.15  # 后期量子蒸馏权重大
                    distill_criterion.temperature = 2.0

                optimizer.zero_grad()

                teacher_logits = None
                teacher_intermediate = None

                if self.teacher_model is not None:
                    with torch.no_grad():
                        teacher_outputs = self.teacher_model(x)
                        teacher_logits = teacher_outputs.logits

                        teacher_intermediate = teacher_outputs.logits  # 简化处理

                student_outputs = self.model(x)
                student_logits = student_outputs.logits

                all_quantum_info = {}
                for name, layer in self.model.named_modules():
                    if hasattr(layer, 'distillation_info') and layer.distillation_info:
                        all_quantum_info.update(layer.distillation_info)
                        layer.distillation_info = {}

                merged_quantum_info = None
                if all_quantum_info:
                    merged_quantum_info = {
                        'z_measurements': [],
                        'x_measurements': [],
                        'correlations': [],
                        'gate_weights': None
                    }

                    for layer_info in all_quantum_info.values():
                        if 'z_measurements' in layer_info:
                            merged_quantum_info['z_measurements'].extend(layer_info['z_measurements'])
                        if 'x_measurements' in layer_info:
                            merged_quantum_info['x_measurements'].extend(layer_info['x_measurements'])
                        if 'correlations' in layer_info:
                            merged_quantum_info['correlations'].extend(layer_info['correlations'])
                        if 'gate_weights' in layer_info and merged_quantum_info['gate_weights'] is None:
                            merged_quantum_info['gate_weights'] = layer_info['gate_weights']

                loss, loss_details = distill_criterion(
                    student_logits.view(-1, student_logits.size(-1)),
                    teacher_logits.view(-1, teacher_logits.size(-1)) if teacher_logits is not None else None,
                    y.view(-1),
                    quantum_info=merged_quantum_info,
                    teacher_intermediate=teacher_intermediate
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                step += 1

                # 更新进度条
                current_lr = scheduler.get_last_lr()[0]

                epoch_pbar.set_postfix({
                    'Step': f'{step}/{self.args.max_steps}',
                    'Loss': f'{loss.item():.4f}',
                    'LR': f'{current_lr:.2e}',
                    'Temp': f'{distill_criterion.temperature:.1f}',
                    'γ': f'{distill_criterion.gamma:.3f}'
                })

                main_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg': f'{epoch_loss / min(step, 100):.4f}',
                    'LR': f'{current_lr:.2e}',
                    'Temp': f'{distill_criterion.temperature:.1f}'
                })
                main_pbar.update(1)

                # 记录详细损失
                if step % 100 == 0:
                    avg_loss = epoch_loss / 100
                    self.exp_logger.info(f"Step {step}: Total={avg_loss:.4f}")

                    for loss_name, loss_val in loss_details.items():
                        if torch.is_tensor(loss_val):
                            self.exp_logger.info(f"  {loss_name}: {loss_val.item():.4f}")

                    self.exp_logger.log_metrics(step, {
                        'train_loss': avg_loss,
                        'learning_rate': current_lr,
                        'temperature': distill_criterion.temperature,
                        'quantum_weight': distill_criterion.gamma
                    })

                    epoch_loss = 0.0

                # 验证
                if step % 500 == 0:
                    epoch_pbar.close()

                    self.exp_logger.info(f"验证开始 - Step {step}")
                    ppl = self.evaluate_ppl_with_loader(val_loader)
                    self.exp_logger.info(f"Step {step}, Validation PPL: {ppl:.2f}")

                    self.exp_logger.log_metrics(step, {
                        'validation_ppl': ppl,
                        'validation_loss': math.log(ppl)
                    })

                    self.model.train()

                    if step < self.args.max_steps:
                        remaining_batches = len(train_loader) - batch_idx - 1
                        if remaining_batches > 0:
                            epoch_pbar = tqdm(
                                total=remaining_batches,
                                desc=f"Epoch Data",
                                unit="batch",
                                position=1,
                                leave=False
                            )

                if step >= self.args.max_steps:
                    break

            epoch_pbar.close()

        main_pbar.close()
        self.exp_logger.info("量子蒸馏训练完成！")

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

        # 量子-经典混合改造
        if self.args.use_quantum:
            self.replace_with_quantum_ffn(model)
            if self.args.freeze_classical:
                self.freeze_classical_parameters(model)

        self.calculate_parameter_comparison(model)

        # 返回加载完成的模型和分词器
        return model, tokenizer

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
                if step % 500 == 0:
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

            param.requires_grad = should_train

            if should_train:
                quantum_param_count += param.numel()
            else:
                classical_param_count += param.numel()

        logger.info(f"可训练参数: {quantum_param_count:,}")
        logger.info(f"冻参数: {classical_param_count:,}")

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