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

# device111 = "cpu"
# name = "facebook/opt-1.3b"
# path = "./models"
# wikitext_path = "./data/wikitext/wikitext-2-raw-v1"
q = "default.qubit"
# n_b = 2
diff = "backprop"

device111 = "cuda"
name = "/home/zhangchenhao/project/pretrained_model/Opt"
wikitext_path = "/home/zhangchenhao/project/dfq_fine_tuning/data/wikitext/wikitext-2-raw-v1"
# q = "lightning.gpu"
# diff = "parameter-shift"
n_b = 2

val_sample_ratio = 0.05

class QuantumFFN(nn.Module):
    def __init__(self, d_model, max_n_qubits=8, max_n_layers=1, q_device="default.qubit"):
        super().__init__()
        self.d_model = d_model
        self.max_n_qubits = max_n_qubits
        self.max_n_layers = max_n_layers

        self.proj_in = nn.Linear(d_model, max_n_qubits)
        self.proj_out = nn.Linear(max_n_qubits, d_model)
        self.scale = nn.Parameter(torch.tensor(0.1))

        self.current_n_qubits = 4
        self.current_n_layers = 1

        self.quantum_layer = self._create_adaptive_quantum_layer(q_device)

    def _create_adaptive_quantum_layer(self, q_device):
        dev = qml.device(q, wires=self.max_n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff)
        def adaptive_circuit(inputs, weights):
            n_qubits_active = self.current_n_qubits
            n_layers_active = self.current_n_layers

            if torch.is_complex(inputs):
                inputs = inputs.real
            if torch.is_complex(weights):
                weights = weights.real

            if len(inputs) >= n_qubits_active:
                qml.templates.AngleEmbedding(inputs[:n_qubits_active], wires=range(n_qubits_active))
            else:
                padded_inputs = torch.zeros(n_qubits_active, device=inputs.device, dtype=inputs.dtype)
                padded_inputs[:len(inputs)] = inputs
                qml.templates.AngleEmbedding(padded_inputs, wires=range(n_qubits_active))

            for layer in range(n_layers_active):
                for i in range(n_qubits_active):
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)

                if n_qubits_active > 1:
                    for i in range(n_qubits_active):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits_active])

                for i in range(n_qubits_active):
                    qml.Rot(weights[layer, i, 3], weights[layer, i, 4], weights[layer, i, 5], wires=i)

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits_active)]

        weight_shapes = {"weights": (self.max_n_layers, self.max_n_qubits, 6)}
        return qml.qnn.TorchLayer(adaptive_circuit, weight_shapes)

    def set_curriculum_stage(self, n_qubits, n_layers):
        self.current_n_qubits = min(n_qubits, self.max_n_qubits)
        self.current_n_layers = min(n_layers, self.max_n_layers)
        logger.info(f"量子FFN设置: {self.current_n_qubits} qubits, {self.current_n_layers} layers")

    # def forward(self, x):
    #     batch_size, seq_len, d_model = x.shape

    #     x_proj = self.proj_in(x)
    #     x_quantum = x_proj[:, :, :self.current_n_qubits]
    #     flat_x = x_quantum.view(-1, self.current_n_qubits)
    #     print("x_proj")

    #     outputs = []
    #     for i in range(flat_x.shape[0]):
    #         single_output = self.quantum_layer(flat_x[i])  # 只传入inputs，不传入控制参数
    #         outputs.append(single_output)

    #     q_out = torch.stack(outputs, dim=0)

    #     print("q_out")

    #     if torch.is_complex(q_out):
    #         q_out = q_out.real

    #     q_extended = torch.zeros(flat_x.shape[0], self.max_n_qubits, device=q_out.device, dtype=q_out.dtype)
    #     q_extended[:, :self.current_n_qubits] = q_out

    #     out = self.proj_out(q_extended)
    #     out = out.view(batch_size, seq_len, d_model)
    #     print("out")
    #     return x + self.scale * out
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        x_proj = self.proj_in(x)
        x_quantum = x_proj[:, :, :self.current_n_qubits]
        flat_x = x_quantum.view(-1, self.current_n_qubits)

        # print("flat_x")
        # print(flat_x.shape)
        
        # q_out = self.quantum_layer(flat_x)
        vectorized_quantum = torch.vmap(self.quantum_layer)
        q_out = vectorized_quantum(flat_x)

        # print("q_out")
        # print(q_out.shape)

        if torch.is_complex(q_out):
            q_out = q_out.real

        q_extended = torch.zeros(flat_x.shape[0], self.max_n_qubits, device=q_out.device, dtype=q_out.dtype)
        q_extended[:, :self.current_n_qubits] = q_out

        out = self.proj_out(q_extended)
        out = out.view(batch_size, seq_len, d_model)

        return x + self.scale * out

class QuantumCurriculumController:
    def __init__(self, model, exp_logger,args=None):
        self.model = model
        self.args = args
        self.exp_logger = exp_logger

        # Stage
        self.curriculum_schedule = [
            {"n_qubits": 4, "n_layers": 1, "steps": 2000, "name": "Stage 1"},
            {"n_qubits": 6, "n_layers": 1, "steps": 3000, "name": "Stage 2"},
            {"n_qubits": 8, "n_layers": 1, "steps": 5000, "name": "Stage 3"}
        ]

        self.current_stage = 0
        self.total_steps_completed = 0

    def should_upgrade(self, current_step):
        cumulative_steps = sum(
            stage["steps"] for stage in self.curriculum_schedule[:self.current_stage + 1]
        )

        if current_step >= cumulative_steps and self.current_stage < len(self.curriculum_schedule) - 1:
            self.current_stage += 1
            next_stage = self.curriculum_schedule[self.current_stage]
            self.exp_logger.info(
                f"升级到 {next_stage['name']}: {next_stage['n_qubits']} qubits, {next_stage['n_layers']} layers")
            return True, next_stage

        return False, None

    def get_current_stage_info(self):
        return self.curriculum_schedule[self.current_stage]

    def upgrade_model(self, stage_info):
        self.exp_logger.info(f"升级所有量子层到: {stage_info['n_qubits']} qubits, {stage_info['n_layers']} layers")

        upgraded_count = 0
        for name, module in self.model.named_modules():
            if isinstance(module, QuantumFFN):
                module.set_curriculum_stage(stage_info['n_qubits'], stage_info['n_layers'])
                upgraded_count += 1

        self.exp_logger.info(f"成功升级 {upgraded_count} 个量子FFN层")

    def upgrade_all_quantum_layers(self, stage_info):
        self.upgrade_model(stage_info)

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
        self.exp_logger.info(f" Original Model Parameters:    {original_model_total:,} ({original_model_total / 1e6:.2f}M)")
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

        self.exp_logger.info(f" Original MLP (replaced layers): {original_replaced_mlp:,} ({original_replaced_mlp / 1e6:.2f}M)")
        self.exp_logger.info(f" Current Quantum FFN:          {current_replaced_total:,} ({current_replaced_total / 1e6:.4f}M)")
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

    def load_wikitext_data(self):
        print("加载 WikiText-2 数据集")

        # 加载数据集
        wikitext = load_dataset(wikitext_path)

        train_dataset_raw = wikitext["train"]
        val_dataset_raw = wikitext["validation"]
        test_dataset_raw = wikitext["test"]

        # val_size = len(val_dataset_raw)
        # val_sample_size = max(1, int(val_size * val_sample_ratio))
        #
        # test_size = len(test_dataset_raw)
        # test_sample_size = max(1, int(test_size * val_sample_ratio))  # 至少保留1个样本
        #
        # train_size = len(train_dataset_raw)
        # train_sample_size = max(1, int(test_size * val_sample_ratio))  # 至少保留1个样本
        #
        # random.seed(42)
        # indices = random.sample(range(val_size), 20)
        # val_dataset_raw = val_dataset_raw.select(indices)
        #
        # indices = random.sample(range(test_size), 20)
        # test_dataset_raw = test_dataset_raw.select(indices)
        #
        # indices = random.sample(range(train_size), 2)
        # train_dataset_raw = train_dataset_raw.select(indices)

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
        self.train_with_curriculum(train_loader, val_loader)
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

    def train_with_curriculum1(self, train_loader, val_loader):
        self.curriculum_controller = QuantumCurriculumController(self.model, self.exp_logger, self.args)

        stage_0 = self.curriculum_controller.curriculum_schedule[0]
        self.curriculum_controller.upgrade_model(stage_0)

        def create_optimizer():
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            return torch.optim.Adam(trainable_params, lr=self.args.learning_rate), trainable_params

        optimizer, trainable_params = create_optimizer()
        self.exp_logger.info(f"初始可训练参数: {sum(p.numel() for p in trainable_params):,}")

        self.model.train()
        criterion = nn.CrossEntropyLoss()
        step = 0
        epoch_loss = 0.0
        current_epoch = 0

        # 主进度条：显示总体训练进度
        main_pbar = tqdm(
            total=self.args.max_steps,
            desc="Curriculum Training",
            unit="step",
            position=0,
            leave=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
        )

        try:
            while step < self.args.max_steps:
                current_epoch += 1

                # Epoch进度条：显示当前epoch的进度
                epoch_pbar = tqdm(
                    train_loader,
                    desc=f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage}",
                    unit="batch",
                    position=1,
                    leave=False,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}, {rate_fmt}] {postfix}"
                )

                for batch_idx, (x, y) in enumerate(epoch_pbar):
                    should_upgrade, stage_info = self.curriculum_controller.should_upgrade(step)
                    if should_upgrade:
                        self.exp_logger.info(
                            f"第 {step} 步：升级量子电路到 Stage {self.curriculum_controller.current_stage}")

                        self.curriculum_controller.upgrade_model(stage_info)

                        old_lr = optimizer.param_groups[0]['lr']
                        optimizer, trainable_params = create_optimizer()

                        for param_group in optimizer.param_groups:
                            param_group['lr'] = old_lr * 0.8

                        self.exp_logger.info(f"升级后可训练参数: {sum(p.numel() for p in trainable_params):,}")

                        # 更新epoch进度条描述（反映新的stage）
                        epoch_pbar.set_description(
                            f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage} (Upgraded)")

                    # 常规训练步骤
                    x, y = x.to(self.model.device), y.to(self.model.device)

                    optimizer.zero_grad()
                    outputs = self.model(x)
                    loss = criterion(outputs.logits.view(-1, outputs.logits.size(-1)), y.view(-1))
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()

                    epoch_loss += loss.item()
                    step += 1

                    # 更新进度条
                    current_lr = optimizer.param_groups[0]['lr']

                    # 更新epoch进度条
                    epoch_pbar.set_postfix({
                        'Step': f'{step}/{self.args.max_steps}',
                        'Loss': f'{loss.item():.4f}',
                        'LR': f'{current_lr:.2e}',
                        'Stage': f'{self.curriculum_controller.current_stage}'
                    })

                    # 更新主进度条
                    avg_loss_display = epoch_loss / min(step, 100) if step <= 100 else epoch_loss / (step % 100 + 1)
                    main_pbar.set_postfix({
                        'Epoch': current_epoch,
                        'Loss': f'{loss.item():.4f}',
                        'Avg': f'{avg_loss_display:.4f}',
                        'LR': f'{current_lr:.2e}',
                        'Stage': f'{self.curriculum_controller.current_stage}'
                    })
                    main_pbar.update(1)

                    # 定期记录和验证
                    if step % 100 == 0:
                        avg_loss = epoch_loss / 100
                        self.exp_logger.info(
                            f"Step {step}, Epoch {current_epoch}, Stage {self.curriculum_controller.current_stage}, Loss: {avg_loss:.4f}")
                        # 记录指标到文件
                        self.exp_logger.log_metrics(step, {
                            'train_loss': avg_loss,
                            'learning_rate': current_lr,
                            'epoch': current_epoch,
                            'stage': self.curriculum_controller.current_stage
                        })
                        epoch_loss = 0.0

                    if step % 500 == 0:
                        # 暂时关闭epoch进度条，显示验证信息
                        epoch_pbar.close()

                        self.exp_logger.info(f"验证中...")
                        ppl = self.evaluate_ppl_with_loader(val_loader)
                        self.exp_logger.info(
                            f"Step {step}, Epoch {current_epoch}, Stage {self.curriculum_controller.current_stage}, PPL: {ppl:.2f}")

                        # 记录验证指标
                        self.exp_logger.log_metrics(step, {
                            'validation_ppl': ppl,
                            'validation_loss': math.log(ppl),
                            'epoch': current_epoch,
                            'stage': self.curriculum_controller.current_stage
                        })

                        self.model.train()

                        # 重新创建epoch进度条（如果还需要继续训练）
                        if step < self.args.max_steps:
                            remaining_batches = len(train_loader) - batch_idx - 1
                            if remaining_batches > 0:
                                epoch_pbar = tqdm(
                                    range(remaining_batches),
                                    desc=f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage}",
                                    unit="batch",
                                    position=1,
                                    leave=False,
                                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}, {rate_fmt}] {postfix}"
                                )

                    if step >= self.args.max_steps:
                        break

                # 关闭当前epoch的进度条
                epoch_pbar.close()

        finally:
            # 确保所有进度条都被关闭
            main_pbar.close()

        self.exp_logger.info("训练完成！")

    def train_with_curriculum(self, train_loader, val_loader):
        self.curriculum_controller = QuantumCurriculumController(self.model, self.exp_logger, self.args)

        stage_0 = self.curriculum_controller.curriculum_schedule[0]
        self.curriculum_controller.upgrade_model(stage_0)

        def create_optimizer_with_scheduler(current_step=0):
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.args.learning_rate,
                weight_decay=0.01
            )

            warmup_steps = 100  # 热身步数
            remaining_steps = self.args.max_steps - current_step

            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=self.args.max_steps,
                num_cycles=0.5,  # 0.5表示半个余弦周期，1.0表示完整周期
                last_epoch=current_step - 1 if current_step > 0 else -1
            )

            return optimizer, trainable_params, scheduler

        optimizer, trainable_params, scheduler = create_optimizer_with_scheduler()
        self.exp_logger.info(f"初始可训练参数: {sum(p.numel() for p in trainable_params):,}")
        self.exp_logger.info(f"学习率调度器: 余弦退火 (热身步数: {min(500, self.args.max_steps // 10)})")

        self.model.train()
        criterion = nn.CrossEntropyLoss()
        step = 0
        epoch_loss = 0.0
        current_epoch = 0

        # 主进度条
        main_pbar = tqdm(
            total=self.args.max_steps,
            desc="Curriculum Training",
            unit="step",
            position=0,
            leave=True,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"
        )

        try:
            while step < self.args.max_steps:
                current_epoch += 1

                epoch_pbar = tqdm(
                    train_loader,
                    desc=f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage}",
                    unit="batch",
                    position=1,
                    leave=False,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}, {rate_fmt}] {postfix}"
                )

                for batch_idx, (x, y) in enumerate(epoch_pbar):
                    should_upgrade, stage_info = self.curriculum_controller.should_upgrade(step)
                    if should_upgrade:
                        self.exp_logger.info(
                            f"第 {step} 步：升级量子电路到 Stage {self.curriculum_controller.current_stage}")

                        self.curriculum_controller.upgrade_model(stage_info)

                        optimizer, trainable_params, scheduler = create_optimizer_with_scheduler(current_step=step)

                        self.exp_logger.info(f"升级后可训练参数: {sum(p.numel() for p in trainable_params):,}")

                        epoch_pbar.set_description(
                            f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage} (Upgraded)")

                    x, y = x.to(self.model.device), y.to(self.model.device)

                    optimizer.zero_grad()
                    outputs = self.model(x)
                    loss = criterion(outputs.logits.view(-1, outputs.logits.size(-1)), y.view(-1))
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()

                    epoch_loss += loss.item()
                    step += 1

                    # 获取当前学习率
                    current_lr = scheduler.get_last_lr()[0]

                    # 更新epoch进度条
                    epoch_pbar.set_postfix({
                        'Step': f'{step}/{self.args.max_steps}',
                        'Loss': f'{loss.item():.4f}',
                        'LR': f'{current_lr:.2e}',
                        'Stage': f'{self.curriculum_controller.current_stage}'
                    })

                    # 更新主进度条
                    avg_loss_display = epoch_loss / min(step, 100) if step <= 100 else epoch_loss / (step % 100 + 1)
                    main_pbar.set_postfix({
                        'Epoch': current_epoch,
                        'Loss': f'{loss.item():.4f}',
                        'Avg': f'{avg_loss_display:.4f}',
                        'LR': f'{current_lr:.2e}',
                        'Stage': f'{self.curriculum_controller.current_stage}'
                    })
                    main_pbar.update(1)

                    # 定期记录和验证
                    if step % 100 == 0:
                        avg_loss = epoch_loss / 100
                        self.exp_logger.info(
                            f"Step {step}, Epoch {current_epoch}, Stage {self.curriculum_controller.current_stage}, Loss: {avg_loss:.4f}, LR: {current_lr:.2e}")

                        self.exp_logger.log_metrics(step, {
                            'train_loss': avg_loss,
                            'learning_rate': current_lr,
                            'epoch': current_epoch,
                            'stage': self.curriculum_controller.current_stage
                        })
                        epoch_loss = 0.0

                    if step % 500 == 0:
                        epoch_pbar.close()

                        self.exp_logger.info(f"验证中...")
                        ppl = self.evaluate_ppl_with_loader(val_loader)
                        self.exp_logger.info(
                            f"Step {step}, Epoch {current_epoch}, Stage {self.curriculum_controller.current_stage}, PPL: {ppl:.2f}, LR: {current_lr:.2e}")

                        self.exp_logger.log_metrics(step, {
                            'validation_ppl': ppl,
                            'validation_loss': math.log(ppl),
                            'epoch': current_epoch,
                            'stage': self.curriculum_controller.current_stage,
                            'learning_rate': current_lr
                        })

                        self.model.train()

                        if step < self.args.max_steps:
                            remaining_batches = len(train_loader) - batch_idx - 1
                            if remaining_batches > 0:
                                epoch_pbar = tqdm(
                                    range(remaining_batches),
                                    desc=f"Epoch {current_epoch} - Stage {self.curriculum_controller.current_stage}",
                                    unit="batch",
                                    position=1,
                                    leave=False,
                                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}, {rate_fmt}] {postfix}"
                                )

                    if step >= self.args.max_steps:
                        break

                epoch_pbar.close()

        finally:
            main_pbar.close()

        self.exp_logger.info("训练完成！")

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
                    max_n_qubits=min(self.args.n_qubits, d_model // 16),
                    max_n_layers=1,
                    q_device=self.args.q_device
                ).to(model_device)

                if layer_type == "opt":
                    # 删除11111111111111111111111111111111111111
                    if hasattr(layers[layer_idx], 'fc1'):
                        delattr(layers[layer_idx], 'fc1')
                    if hasattr(layers[layer_idx], 'fc2'):
                        delattr(layers[layer_idx], 'fc2')
                    if hasattr(layers[layer_idx], 'activation_fn'):
                        delattr(layers[layer_idx], 'activation_fn')

                    # 添加量子FFN
                    layers[layer_idx].add_module('quantum_ffn', quantum_ffn)

                    # 修改前向传播
                    self._patch_opt_layer_forward(layers[layer_idx], quantum_ffn)
                    logger.info("替换成功")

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
        base_log_dir="./experiment_logs",
        experiment_name="quantum_ffn_training",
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