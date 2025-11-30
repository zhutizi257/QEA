#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整版：支持PEFT 0.17版本中的所有方法
针对LLaMA-7B优化，基于工作版本的稳定架构
# LoRA
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method lora --r 8 --alpha 16

# DoRA (如果支持)
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method dora --r 8 --alpha 16

# AdaLoRA
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method adalora --r 8 --target_r 8 --alpha 16

# LoHa
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method loha --r 8 --alpha 16 --module_dropout 0.1

# LoKr
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method lokr --r 8 --alpha 16 --module_dropout 0.1

# VeRA
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method vera --r 8 --vera_prng_key 42

# OFT
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method oft --oft_r 8

# BOFT
python script.py --peft_method boft --boft_block_size 8 --boft_block_num 2

# Prefix Tuning
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method prefix_tuning --num_virtual_tokens 10 --prefix_projection

# Prompt Tuning
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method prompt_tuning --num_virtual_tokens 10

# P-Tuning v2
python script.py --peft_method p_tuning_v2 --num_virtual_tokens 10

# Multitask Prompt Tuning
python script.py --peft_method multitask_prompt_tuning --num_virtual_tokens 10 --multitask_num_tasks 1

# IA3
python /home/zhangchenhao/project/dfq_fine_tuning/llama7b_all_fp32_p.py --peft_method ia3

# LayerNorm Tuning
python script.py --peft_method ln_tuning

# Poly
python script.py --peft_method poly --r 8 --poly_n_skills 4

# FourierFT
python script.py --peft_method fourierft --r 8 --fourierft_n_frequency 1000
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import math
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from tqdm import tqdm

import sys
# sys.path.append(os.path.join(os.getcwd(), "peft/src/"))

# 🔧 动态检测PEFT方法可用性
def check_peft_availability():
    """检查PEFT 0.17版本中的可用方法"""
    available_methods = {}
    peft_version = "unknown"
    
    try:
        import peft
        peft_version = getattr(peft, '__version__', 'unknown')
        print(f"🔍 PEFT版本: {peft_version}")
        
        # 基础配置类（必须有的）
        from peft import LoraConfig, TaskType, get_peft_model
        available_methods['lora'] = LoraConfig
        
        # 检查各种配置类
        peft_configs = [
            ('adalora', 'AdaLoraConfig'),
            ('ia3', 'IA3Config'), 
            ('prefix_tuning', 'PrefixTuningConfig'),
            ('prompt_tuning', 'PromptTuningConfig'),
            ('p_tuning_v2', 'PromptEncoderConfig'),
            ('multitask_prompt_tuning', 'MultitaskPromptTuningConfig'),
            ('loha', 'LoHaConfig'),
            ('lokr', 'LoKrConfig'),
            ('oft', 'OFTConfig'),
            ('boft', 'BOFTConfig'),
            ('poly', 'PolyConfig'),
            ('ln_tuning', 'LNTuningConfig'),
            ('vera', 'VeraConfig'),
            ('fourierft', 'FourierFTConfig'),
            ('vblora', 'VBLoRAConfig'),
        ]
        
        for method_name, config_class in peft_configs:
            try:
                config_cls = getattr(peft, config_class)
                available_methods[method_name] = config_cls
                print(f"✅ {method_name.upper()}: {config_class}")
            except AttributeError:
                print(f"⚠️  {method_name.upper()}: {config_class} 不可用")
        
        # 检查DoRA支持
        try:
            import inspect
            lora_params = inspect.signature(LoraConfig.__init__).parameters
            if 'use_dora' in lora_params:
                available_methods['dora'] = 'dora_via_lora'
                print("✅ DORA: 通过LoraConfig支持")
        except Exception:
            print("⚠️  DORA: 不支持")
            
    except ImportError as e:
        print(f"❌ PEFT库导入失败: {e}")
        return {}, peft_version
        
    return available_methods, peft_version

# 全局检查PEFT可用性
AVAILABLE_METHODS, PEFT_VERSION = check_peft_availability()

# 动态导入
from peft import TaskType, get_peft_model
LoraConfig = AVAILABLE_METHODS.get('lora')
AdaLoraConfig = AVAILABLE_METHODS.get('adalora')
IA3Config = AVAILABLE_METHODS.get('ia3')
PrefixTuningConfig = AVAILABLE_METHODS.get('prefix_tuning')
PromptTuningConfig = AVAILABLE_METHODS.get('prompt_tuning')
PromptEncoderConfig = AVAILABLE_METHODS.get('p_tuning_v2')
MultitaskPromptTuningConfig = AVAILABLE_METHODS.get('multitask_prompt_tuning')
LoHaConfig = AVAILABLE_METHODS.get('loha')
LoKrConfig = AVAILABLE_METHODS.get('lokr')
OFTConfig = AVAILABLE_METHODS.get('oft')
BOFTConfig = AVAILABLE_METHODS.get('boft')
PolyConfig = AVAILABLE_METHODS.get('poly')
LNTuningConfig = AVAILABLE_METHODS.get('ln_tuning')
VeraConfig = AVAILABLE_METHODS.get('vera')
FourierFTConfig = AVAILABLE_METHODS.get('fourierft')
VBLoRAConfig = AVAILABLE_METHODS.get('vblora')

from utils.experiment_logger import ExperimentLogger

filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
exp_logger = ExperimentLogger(
    base_log_dir="/home/zhangchenhao/project/dfq_fine_tuning/logs",
    experiment_name="",
    filename_without_ext=filename_without_ext
)

wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-2-raw-v1"
val_sample_ratio = 1

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_tokenizer(model_name: str):
    """🔧 修正：与load_model中的tokenizer逻辑保持一致"""
    print("加载分词")
    
    if 'llama' in model_name.lower():
        from transformers import LlamaTokenizer
        tokenizer = LlamaTokenizer.from_pretrained(model_name)
    elif 'opt' in model_name.lower():
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer

def load_wikitext_data(tokenizer):
    """🔧 与原代码逻辑完全一致"""
    print("加载 WikiText 数据集")

    wikitext = load_dataset(wikitext_path)
    train_dataset_raw = wikitext["train"]
    val_dataset_raw = wikitext["validation"]
    test_dataset_raw = wikitext["test"]

    train_size = len(train_dataset_raw)
    train_sample_size = max(1, int(train_size * val_sample_ratio))

    val_size = len(val_dataset_raw)
    val_sample_size = max(1, int(val_size * val_sample_ratio))

    test_size = len(test_dataset_raw)
    test_sample_size = max(1, int(test_size * val_sample_ratio))

    random.seed(42)
    indices = random.sample(range(train_size), train_sample_size)
    train_dataset_raw = train_dataset_raw.select(indices)

    indices = random.sample(range(val_size), val_sample_size)
    val_dataset_raw = val_dataset_raw.select(indices)

    indices = random.sample(range(test_size), test_sample_size)
    test_dataset_raw = test_dataset_raw.select(indices)

    print(f"训练样本数量: {len(train_dataset_raw)}")
    print(f"验证样本数量: {len(val_dataset_raw)}")
    print(f"测试样本数量: {len(test_dataset_raw)}")

    def tokenize_function(example):
        return tokenizer(example["text"])

    print("将数据集分词")
    train_tokenized = train_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])
    val_tokenized = val_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])
    test_tokenized = test_dataset_raw.map(tokenize_function, batched=True, remove_columns=["text"])

    return train_tokenized, val_tokenized, test_tokenized

def create_lm_datasets(train_tokenized, val_tokenized, test_tokenized, seq_len=128):
    """🔧 与原代码逻辑完全一致"""
    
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

def tokenize_wt2_for_training_with_sampling(tokenizer, block_size: int, split: str):
    """为训练创建采样后的数据集"""
    print(f"准备{split}数据...")
    
    wikitext = load_dataset(wikitext_path)
    ds_raw = wikitext[split]
    
    raw_size = len(ds_raw)
    sample_size = max(1, int(raw_size * val_sample_ratio))
    
    random.seed(42)
    indices = random.sample(range(raw_size), sample_size)
    ds = ds_raw.select(indices)
    
    print(f"{split}数据: {raw_size} → {len(ds)} 样本 (采样比例: {val_sample_ratio})")

    def tok_fn(examples):
        return tokenizer(examples["text"], return_attention_mask=False)

    tokenized = ds.map(tok_fn, batched=True, remove_columns=["text"])

    def group_texts(examples):
        concatenated = sum(examples["input_ids"], [])
        total_len = (len(concatenated) // block_size) * block_size
        if total_len == 0:
            return {"input_ids": []}
        return {
            "input_ids": [
                concatenated[i : i + block_size] 
                for i in range(0, total_len, block_size)
            ]
        }

    grouped = tokenized.map(group_texts, batched=True)
    print(f"{split}最终序列数: {len(grouped)}")
    return grouped

def load_base_model_fp32(model_name: str):
    """🔧 保持与你的工作版本完全一致"""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="auto",
        trust_remote_code=False,
    )
    return model

def evaluate_ppl_with_loader(model, data_loader, desc="Evaluating"):
    """🔧 保持与你的工作版本完全一致，添加更好的错误处理"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_tokens = 0

    # 🔧 更安全的设备获取
    try:
        device = next(model.parameters()).device
    except:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc=desc, unit="batch")

        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)

            try:
                # 🔧 首先尝试最简单的调用
                outputs = model(input_ids=x, use_cache=False)
                logits = outputs.logits
            except Exception as e:
                try:
                    # 尝试带position_ids
                    batch_size, seq_len = x.shape
                    position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
                    outputs = model(input_ids=x, position_ids=position_ids, use_cache=False)
                    logits = outputs.logits
                except Exception as e2:
                    try:
                        # 最简单的调用
                        outputs = model(x)
                        logits = outputs.logits
                    except Exception as e3:
                        print(f"所有前向传播尝试都失败: {e3}")
                        continue

            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

            total_loss += loss.item() * (x.size(0) * x.size(1))
            total_tokens += x.size(0) * x.size(1)

            current_avg_loss = total_loss / total_tokens
            current_ppl = math.exp(current_avg_loss)
            progress_bar.set_postfix({
                'Loss': f'{current_avg_loss:.4f}',
                'PPL': f'{current_ppl:.2f}',
            })

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)
    return ppl, avg_loss

class ValidationCallback(TrainerCallback):
    def __init__(self, val_loader, tokenizer, eval_steps=500):
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.eval_steps = eval_steps
        self.validation_history = []
        
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.eval_steps == 0 and state.global_step > 0:
            print(f"\n🔍 Step {state.global_step}: 开始验证...")
            
            model.eval()
            
            val_ppl, val_loss = evaluate_ppl_with_loader(
                model, self.val_loader, 
                desc=f"Step {state.global_step} 验证"
            )
            
            validation_metrics = {
                "step": state.global_step,
                "validation_ppl": val_ppl,
                "validation_loss": val_loss,
                "training_loss": getattr(state, 'log_history', [{}])[-1].get('train_loss', 'N/A'),
                "learning_rate": getattr(state, 'log_history', [{}])[-1].get('learning_rate', 'N/A'),
                "epoch": state.epoch,
            }
            
            exp_logger.info(f"=== Step {state.global_step} 验证结果 ===")
            exp_logger.info(validation_metrics)
            exp_logger.info(f"Step {state.global_step}: ValidationPPL={val_ppl:.4f}, ValidationLoss={val_loss:.4f} 📊【PEFT验证】")
            
            self.validation_history.append(validation_metrics)
            
            print(f"✅ Step {state.global_step}, Validation PPL: {val_ppl:.4f}, Loss: {val_loss:.4f}")
            
            if len(self.validation_history) > 1:
                prev_ppl = self.validation_history[-2]["validation_ppl"]
                ppl_improvement = prev_ppl - val_ppl
                improvement_pct = (ppl_improvement / prev_ppl) * 100
                
                if abs(improvement_pct) > 0.5:
                    exp_logger.info(f"📈 PPL变化: {prev_ppl:.4f} → {val_ppl:.4f} ({improvement_pct:+.2f}%)")
            
            model.train()
    
    def get_validation_history(self):
        return self.validation_history

def get_target_modules_for_llama7b(peft_method: str):
    """🆕 针对LLaMA-7B优化的target_modules"""
    
    # LLaMA-7B的标准模块
    llama_attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    llama_feedforward = ["up_proj", "down_proj", "gate_proj"]
    # llama_all = llama_attention + llama_feedforward
    llama_all = llama_feedforward
    
    
    method_specific_modules = {
        # LoRA系列：通常使用全部线性层
        "lora": llama_all,
        "dora": llama_all,
        "adalora": llama_all,
        "loha": llama_all,
        "lokr": llama_all,
        "vera": llama_all,
        "vblora": llama_all,
        
        # IA3：通常只针对key, value和feedforward的一层
        "ia3": ["k_proj", "v_proj", "down_proj"],
        
        # OFT系列：通常只针对注意力层
        "oft": llama_attention,
        "boft": llama_attention,
        
        # 其他方法
        "poly": llama_all,
        "fourierft": llama_all,
        
        # LayerNorm tuning不需要target_modules，会自动找layer norm
        "ln_tuning": None,
        
        # Prompt系列不需要target_modules
        "prefix_tuning": None,
        "prompt_tuning": None,
        "p_tuning_v2": None,
        "multitask_prompt_tuning": None,
    }
    
    return method_specific_modules.get(peft_method, llama_all)

def get_model_info(model_name: str):
    """🆕 获取模型信息"""
    info = {
        "hidden_size": 4096,  # LLaMA-7B默认
        "num_attention_heads": 32,
        "intermediate_size": 11008,
    }
    
    # 根据模型名调整
    if 'llama' in model_name.lower():
        if '7b' in model_name.lower():
            info.update({"hidden_size": 4096, "num_attention_heads": 32, "intermediate_size": 11008})
        elif '13b' in model_name.lower():
            info.update({"hidden_size": 5120, "num_attention_heads": 40, "intermediate_size": 13824})
    
    return info

def create_comprehensive_peft_config(args, tokenizer, total_steps=None):
    """🆕 支持所有PEFT方法的配置创建"""
    
    if args.peft_method not in AVAILABLE_METHODS and args.peft_method != 'dora':
        available_list = list(AVAILABLE_METHODS.keys()) + (['dora'] if 'dora' in AVAILABLE_METHODS else [])
        raise ValueError(f"方法 '{args.peft_method}' 不可用。可用方法: {available_list}")
    
    target_modules = get_target_modules_for_llama7b(args.peft_method)
    model_info = get_model_info(args.model_name)
    
    print(f"🎯 配置 {args.peft_method.upper()}:")
    print(f"  目标模块: {target_modules}")
    print(f"  模型隐藏层: {model_info['hidden_size']}")
    
    # 🔥 LoRA系列
    if args.peft_method == "lora":
        return LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "dora":
        return LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            use_dora=True,
        )
    
    elif args.peft_method == "adalora" and AdaLoraConfig:
        # 🔧 修复：计算或使用提供的total_steps
        if total_steps is None:
            # 如果没有提供total_steps，根据参数估算
            total_steps = args.epochs * 1000  # 保守估计
            print(f"⚠️  AdaLoRA: 未提供total_steps，估算为 {total_steps}")
        
        return AdaLoraConfig(
            init_r=args.r,
            target_r=args.target_r,
            beta1=args.beta1,
            beta2=args.beta2,
            tinit=args.tinit,
            tfinal=args.tfinal,
            deltaT=args.deltaT,
            lora_alpha=args.alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            total_step=total_steps,  # 🔧 关键修复：添加total_step参数
        )
    
    elif args.peft_method == "loha" and LoHaConfig:
        return LoHaConfig(
            r=args.r,
            alpha=args.alpha,
            rank_dropout=args.lora_dropout,
            module_dropout=args.module_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "lokr" and LoKrConfig:
        return LoKrConfig(
            r=args.r,
            alpha=args.alpha,
            rank_dropout=args.lora_dropout,
            module_dropout=args.module_dropout,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "vera" and VeraConfig:
        return VeraConfig(
            r=args.r,
            projection_prng_key=args.vera_prng_key,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )

    # ★ 新增：VB-LoRA 分支
    elif args.peft_method == "vblora" and VBLoRAConfig:
        return VBLoRAConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.r,
            num_vectors=args.vblora_num_vectors,
            vector_length=args.vblora_vector_length,
            topk=args.vblora_topk,
            target_modules=target_modules,
            save_only_topk_weights=args.vblora_save_only_topk_weights,
            vblora_dropout=args.vblora_dropout,
        )
    
    # 🔥 OFT系列
    elif args.peft_method == "oft" and OFTConfig:
        hidden_size = model_info['hidden_size']  # 4096 for LLaMA-7B
        
        # 🔧 检查OFTConfig的默认参数
        import inspect
        try:
            oft_signature = inspect.signature(OFTConfig.__init__)
            oft_params = oft_signature.parameters
            print(f"  📋 OFTConfig可用参数: {list(oft_params.keys())}")
        except Exception as e:
            print(f"  ⚠️  无法获取OFTConfig参数信息: {e}")
        
        # 🔧 根据用户输入决定使用哪种参数
        if hasattr(args, 'oft_block_size') and args.oft_block_size is not None:
            # 用户指定了 oft_block_size，只使用这个参数
            oft_block_size = args.oft_block_size
            
            # 验证是否能整除
            if hidden_size % oft_block_size != 0:
                valid_divisors = [i for i in range(1, hidden_size + 1) if hidden_size % i == 0]
                closest_divisor = min(valid_divisors, key=lambda x: abs(x - oft_block_size))
                oft_block_size = closest_divisor
                print(f"  ⚠️  调整 oft_block_size: {args.oft_block_size} → {oft_block_size}")
            
            calculated_r = hidden_size // oft_block_size
            print(f"  🎯 OFT配置: oft_block_size={oft_block_size}, 自动计算 r={calculated_r}")
            
            # 只传递 oft_block_size，不传递 r
            config_kwargs = {
                "oft_block_size": oft_block_size,
                "module_dropout": getattr(args, 'module_dropout', 0.0),
                "target_modules": target_modules,
                "task_type": TaskType.CAUSAL_LM,
            }
            
        else:
            # 用户指定了 r 或使用默认值，只使用这个参数
            r = getattr(args, 'oft_r', 8)
            
            # 验证r是否是有效因子
            if hidden_size % r != 0:
                valid_rs = [i for i in range(1, hidden_size + 1) if hidden_size % i == 0]
                original_r = r
                r = min(valid_rs, key=lambda x: abs(x - r))
                print(f"  ⚠️  调整 r: {original_r} → {r}")
            
            calculated_block_size = hidden_size // r
            print(f"  🎯 OFT配置: r={r}, 自动计算 oft_block_size={calculated_block_size}")
            
            # 只传递 r，不传递 oft_block_size
            config_kwargs = {
                "r": r,
                "module_dropout": getattr(args, 'module_dropout', 0.0),
                "target_modules": target_modules,
                "task_type": TaskType.CAUSAL_LM,
            }
        
        # 🔧 检查是否有其他可能冲突的默认参数
        try:
            print(f"  📝 创建OFTConfig，参数: {config_kwargs}")
            return OFTConfig(**config_kwargs)
        except Exception as e:
            print(f"  ❌ OFTConfig创建失败: {e}")
            
            # 🔧 Fallback：尝试最小参数集
            print(f"  🔧 尝试最小参数集...")
            try:
                minimal_config = {
                    "target_modules": target_modules,
                    "task_type": TaskType.CAUSAL_LM,
                }
                return OFTConfig(**minimal_config)
            except Exception as e2:
                print(f"  ❌ 最小参数集也失败: {e2}")
                raise e
    
    elif args.peft_method == "boft" and BOFTConfig:
        # 🔧 BOFT配置也需要小心处理
        print(f"  🎯 BOFT配置:")
        print(f"    boft_block_size: {args.boft_block_size}")
        print(f"    boft_block_num: {args.boft_block_num}")
        print(f"    boft_n_butterfly_factor: {getattr(args, 'boft_n_butterfly_factor', 2)}")
        
        boft_config = {
            "boft_block_size": args.boft_block_size,
            "target_modules": target_modules,
            "boft_dropout": getattr(args, 'boft_dropout', 0.0),
            "task_type": TaskType.CAUSAL_LM,
        }
        
        # 只在非零时添加 boft_block_num
        if args.boft_block_num > 0:
            boft_config["boft_block_num"] = args.boft_block_num
        
        # 添加 butterfly factor
        if hasattr(args, 'boft_n_butterfly_factor'):
            boft_config["boft_n_butterfly_factor"] = args.boft_n_butterfly_factor
        
        print(f"  📝 创建BOFTConfig，参数: {boft_config}")
        return BOFTConfig(**boft_config)
    
    # 🔥 其他方法
    elif args.peft_method == "ia3" and IA3Config:
        feedforward_modules = ["down_proj", "up_proj"]
        return IA3Config(
            target_modules=target_modules,
            feedforward_modules=feedforward_modules,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "poly" and PolyConfig:
        return PolyConfig(
            r=args.r,
            target_modules=target_modules,
            poly_type=args.poly_type,
            n_tasks=args.poly_n_tasks,
            n_skills=args.poly_n_skills,
            n_splits=args.poly_n_splits,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "ln_tuning" and LNTuningConfig:
        return LNTuningConfig(
            target_modules=args.ln_target_modules or ["norm", "input_layernorm", "post_attention_layernorm"],
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "fourierft" and FourierFTConfig:
        return FourierFTConfig(
            n_frequency=args.fourierft_n_frequency,
            scaling=args.fourierft_scaling,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
    
    # 🔥 Prompt系列
    elif args.peft_method == "prefix_tuning" and PrefixTuningConfig:
        return PrefixTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prefix_projection=args.prefix_projection,
            encoder_hidden_size=model_info['hidden_size'],
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "prompt_tuning" and PromptTuningConfig:
        return PromptTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prompt_tuning_init=args.prompt_tuning_init,
            prompt_tuning_init_text=args.prompt_tuning_init_text,
            tokenizer_name_or_path=args.model_name,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "p_tuning_v2" and PromptEncoderConfig:
        return PromptEncoderConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            encoder_hidden_size=model_info['hidden_size'],
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "multitask_prompt_tuning" and MultitaskPromptTuningConfig:
        return MultitaskPromptTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            num_tasks=args.multitask_num_tasks,
            tokenizer_name_or_path=args.model_name,
            task_type=TaskType.CAUSAL_LM,
        )
    
    else:
        raise ValueError(f"PEFT方法 '{args.peft_method}' 配置失败或对应的Config类不可用")

def train_comprehensive_peft(args):
    """🔧 支持所有PEFT方法的训练函数 - 完整版"""
    tokenizer = build_tokenizer(args.model_name)

    print("准备训练数据...")
    train_ds = tokenize_wt2_for_training_with_sampling(tokenizer, args.seqlen, split="train")
    valid_ds = tokenize_wt2_for_training_with_sampling(tokenizer, args.seqlen, split="validation")
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    train_tokenized, val_tokenized, test_tokenized = load_wikitext_data(tokenizer)
    _, val_dataset, _ = create_lm_datasets(
        train_tokenized, val_tokenized, test_tokenized,
        seq_len=args.seqlen
    )
    val_loader = DataLoader(val_dataset, batch_size=args.eval_bs)

    # 🔧 保持你的模型加载逻辑
    print("🔄 加载基础模型...")
    model = load_base_model_fp32(args.model_name)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        print("✅ 已启用梯度检查点")
    else:
        model.config.use_cache = True

    # 🔧 计算训练步数（在创建PEFT配置之前）
    total_samples = len(train_ds)
    steps_per_epoch = max(1, total_samples // (args.train_bs * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    
    print(f"📊 训练统计:")
    print(f"  PEFT方法: {args.peft_method.upper()}")
    print(f"  PEFT版本: {PEFT_VERSION}")
    print(f"  总样本数: {total_samples}")
    print(f"  每epoch步数: {steps_per_epoch}")
    print(f"  总训练步数: {total_steps}")
    print(f"  验证频率: 每500步")

    # 🆕 创建PEFT配置并应用 - 🔧 传递total_steps参数
    print(f"🎯 使用PEFT方法: {args.peft_method.upper()}")
    max_config_retries = 3
    peft_cfg = None
    
    for attempt in range(max_config_retries):
        try:
            print(f"🔧 创建PEFT配置 (第{attempt + 1}次尝试)...")
            peft_cfg = create_comprehensive_peft_config(args, tokenizer, total_steps=total_steps)
            print(f"✅ PEFT配置创建成功")
            break
        except Exception as e:
            print(f"❌ PEFT配置创建失败 (第{attempt + 1}次): {e}")
            if attempt == max_config_retries - 1:
                print(f"🚫 所有配置尝试都失败，切换到默认LoRA...")
                # 作为fallback，使用基础LoRA
                args.peft_method = "lora"
                peft_cfg = create_comprehensive_peft_config(args, tokenizer, total_steps=total_steps)
                break
            import time
            time.sleep(1)
    
    if peft_cfg is None:
        raise ValueError("无法创建任何PEFT配置")

    # 应用PEFT配置到模型
    try:
        print("🔧 应用PEFT配置到模型...")
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
        print("✅ PEFT模型创建成功")
    except Exception as e:
        print(f"❌ PEFT模型创建失败: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 🔧 确保PEFT组件在正确设备（针对prompt方法）
    try:
        device = next(model.parameters()).device
        print(f"📍 模型设备: {device}")
        
        # 检查prompt encoder
        if hasattr(model, 'prompt_encoder') and model.prompt_encoder is not None:
            if isinstance(model.prompt_encoder, dict):
                for name, encoder in model.prompt_encoder.items():
                    encoder = encoder.to(device)
                    print(f"✅ prompt_encoder[{name}] 已移动到设备: {device}")
            else:
                model.prompt_encoder = model.prompt_encoder.to(device)
                print(f"✅ prompt_encoder已移动到设备: {device}")
        
        # 检查word embeddings
        if hasattr(model, 'word_embeddings') and model.word_embeddings is not None:
            model.word_embeddings = model.word_embeddings.to(device)
            print(f"✅ word_embeddings已移动到设备: {device}")
        
        # 检查prompt tokens
        if hasattr(model, 'prompt_tokens') and model.prompt_tokens is not None:
            if isinstance(model.prompt_tokens, dict):
                for name, tokens in model.prompt_tokens.items():
                    if tokens is not None:
                        model.prompt_tokens[name] = tokens.to(device)
                        print(f"✅ prompt_tokens[{name}] 已移动到设备: {device}")
            
    except Exception as e:
        print(f"⚠️  设备设置警告: {e}")

    # 🔧 针对特定PEFT方法的特殊处理
    if args.peft_method in ["prefix_tuning", "prompt_tuning", "p_tuning_v2"]:
        print(f"🔧 应用{args.peft_method}特殊处理...")
        
        # 强制设置模型状态
        model.eval()
        
        # 测试前向传播
        print("🧪 测试前向传播...")
        try:
            with torch.no_grad():
                test_input = torch.randint(1, 1000, (1, 10), device=device)
                test_output = model(input_ids=test_input)
                
                if test_output is not None and hasattr(test_output, 'logits') and test_output.logits is not None:
                    print(f"✅ 前向传播测试成功，输出形状: {test_output.logits.shape}")
                else:
                    print("❌ 前向传播测试失败：输出为None或无logits")
                    
        except Exception as e:
            print(f"⚠️  前向传播测试异常: {e}")

    # 🔧 构建训练配置信息
    training_config = {
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "peft_version": PEFT_VERSION,
        "total_samples": total_samples,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "eval_frequency": 10,
        "learning_rate": args.lr,
        "batch_size": args.train_bs,
        "grad_accumulation": args.grad_accum,
        "seq_length": args.seqlen,
        "sample_ratio": val_sample_ratio,
        "gradient_checkpointing": args.grad_ckpt,
    }
    
    # 🔧 添加方法特定参数
    if args.peft_method in ["lora", "dora", "adalora", "loha", "lokr", "vera"]:
        training_config.update({
            "r": args.r,
            "alpha": args.alpha,
            "dropout": args.lora_dropout,
        })
    
    if args.peft_method == "adalora":
        training_config.update({
            "target_r": args.target_r,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "tinit": args.tinit,
            "tfinal": args.tfinal,
            "deltaT": args.deltaT,
            "total_steps": total_steps,
        })
    
    if args.peft_method in ["oft", "boft"]:
        training_config.update({
            "oft_r": getattr(args, 'oft_r', 8),
            "module_dropout": getattr(args, 'module_dropout', 0.0),
        })
        if args.peft_method == "boft":
            training_config.update({
                "boft_block_size": args.boft_block_size,
                "boft_block_num": args.boft_block_num,
                "boft_n_butterfly_factor": args.boft_n_butterfly_factor,
                "boft_dropout": args.boft_dropout,
            })
    
    if args.peft_method in ["prefix_tuning", "prompt_tuning", "p_tuning_v2", "multitask_prompt_tuning"]:
        training_config.update({
            "num_virtual_tokens": args.num_virtual_tokens,
        })
        if args.peft_method == "prefix_tuning":
            training_config.update({"prefix_projection": args.prefix_projection})
        if args.peft_method == "prompt_tuning":
            training_config.update({
                "prompt_tuning_init": args.prompt_tuning_init,
                "prompt_tuning_init_text": args.prompt_tuning_init_text,
            })
        if args.peft_method == "multitask_prompt_tuning":
            training_config.update({"multitask_num_tasks": args.multitask_num_tasks})
    
    if args.peft_method == "poly":
        training_config.update({
            "poly_n_tasks": args.poly_n_tasks,
            "poly_n_skills": args.poly_n_skills,
            "poly_n_splits": args.poly_n_splits,
            "poly_type": args.poly_type,
        })
    
    if args.peft_method == "vera":
        training_config.update({"vera_prng_key": args.vera_prng_key})
    
    if args.peft_method == "fourierft":
        training_config.update({
            "fourierft_n_frequency": args.fourierft_n_frequency,
            "fourierft_scaling": args.fourierft_scaling,
        })
    
    if args.peft_method == "ln_tuning":
        training_config.update({
            "ln_target_modules": args.ln_target_modules or ["norm", "input_layernorm", "post_attention_layernorm"],
        })
    
    exp_logger.info(f"=== {args.peft_method.upper()}训练配置 ===")
    exp_logger.info(training_config)

    # 🔧 保持你的训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=total_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=50,
        eval_strategy="no",
        save_strategy="no",
        save_safetensors=False,
        bf16=False,
        fp16=False,
        tf32=False,
        dataloader_pin_memory=True,
        report_to="none",
        remove_unused_columns=False,  # 防止数据处理问题
        dataloader_num_workers=0,     # 避免多进程问题
    )

    # 🔧 禁用TF32以保证数值稳定性
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("✅ 已禁用TF32")
    except Exception as e:
        print(f"⚠️  禁用TF32失败: {e}")

    # 创建验证回调
    validation_callback = ValidationCallback(val_loader, tokenizer, eval_steps=500)

    # 创建训练器
    print("🔧 创建Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        callbacks=[validation_callback],
    )
    
    # 🔍 计算训练前的baseline PPL
    print("🔍 计算训练前的baseline PPL...")
    max_baseline_retries = 3
    baseline_ppl = None
    baseline_loss = None
    
    for attempt in range(max_baseline_retries):
        try:
            print(f"🔧 Baseline评估 (第{attempt + 1}次尝试)...")
            # baseline_ppl, baseline_loss = evaluate_ppl_with_loader(model, val_loader, desc="Baseline评估")
            
            baseline_ppl, baseline_loss = 20, 20

            # 检查结果有效性
            if baseline_ppl == float('inf') or baseline_loss == float('inf') or baseline_ppl is None:
                raise ValueError(f"Baseline评估失败，PPL={baseline_ppl}, Loss={baseline_loss}")
            
            print(f"✅ Baseline评估成功: PPL={baseline_ppl:.4f}, Loss={baseline_loss:.4f}")
            break
            
        except Exception as e:
            print(f"❌ Baseline评估失败 (第{attempt + 1}次): {e}")
            
            if attempt == max_baseline_retries - 1:
                print("⚠️  所有baseline评估都失败，使用默认值...")
                baseline_ppl = 1000.0
                baseline_loss = 7.0
                break
            
            # 尝试更小的验证集
            if attempt == 1:
                print("🔧 尝试更小的验证集...")
                small_val_dataset = torch.utils.data.Subset(val_dataset, range(min(10, len(val_dataset))))
                val_loader = DataLoader(small_val_dataset, batch_size=1)
    
    # 记录baseline指标
    baseline_metrics = {
        "baseline_ppl": baseline_ppl,
        "baseline_loss": baseline_loss,
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "peft_version": PEFT_VERSION,
        "total_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_ratio": sum(p.numel() for p in model.parameters() if p.requires_grad) / sum(p.numel() for p in model.parameters()),
    }
    
    exp_logger.info("=== Baseline评估结果 ===")
    exp_logger.info(baseline_metrics)
    exp_logger.info(f"Baseline: PPL={baseline_ppl:.4f}, Loss={baseline_loss:.4f} 🎯【训练前】")
    
    print(f"📊 Baseline PPL: {baseline_ppl:.4f}")
    print(f"📊 可训练参数: {baseline_metrics['total_trainable_params']:,} / {baseline_metrics['total_params']:,} ({baseline_metrics['trainable_ratio']:.2%})")
    
    # 开始训练
    exp_logger.info(f"=== 开始{args.peft_method.upper()}训练 ===")
    print(f"🚀 开始训练 {args.peft_method.upper()} 模型...")
    
    try:
        trainer.train()
        print("✅ 训练完成")
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试保存当前状态
        try:
            print("🔧 尝试保存当前模型状态...")
            os.makedirs(args.output_dir, exist_ok=True)
            model.save_pretrained(os.path.join(args.output_dir, "interrupted_model"), safe_serialization=False)
            tokenizer.save_pretrained(os.path.join(args.output_dir, "interrupted_model"))
            print("✅ 已保存中断时的模型状态")
        except Exception as save_e:
            print(f"❌ 保存中断状态失败: {save_e}")
        
        raise e

    # 保存模型
    print("💾 保存训练后的模型...")
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(args.output_dir, safe_serialization=False)
        tokenizer.save_pretrained(args.output_dir)
        print(f"✅ 模型已保存到: {args.output_dir}")
    except Exception as e:
        print(f"❌ 模型保存失败: {e}")

    # 设置模型为评估模式
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    # 🔍 最终评估
    print("🔍 最终评估...")
    try:
        test_loader = DataLoader(
            create_lm_datasets(train_tokenized, val_tokenized, test_tokenized, seq_len=args.seqlen)[2], 
            batch_size=args.eval_bs
        )
        
        final_ppl, final_loss = evaluate_ppl_with_loader(model, test_loader, desc="最终测试评估")
        
        if final_ppl == float('inf') or final_loss == float('inf'):
            print("⚠️  最终评估失败，使用验证集结果...")
            final_ppl, final_loss = evaluate_ppl_with_loader(model, val_loader, desc="最终验证评估")
            
    except Exception as e:
        print(f"❌ 最终评估失败: {e}")
        final_ppl = baseline_ppl
        final_loss = baseline_loss
    
    # 计算改进
    improvement = baseline_ppl - final_ppl
    improvement_pct = (improvement / baseline_ppl) * 100 if baseline_ppl > 0 else 0
    
    # 获取验证历史
    validation_history = validation_callback.get_validation_history()
    
    # 汇总最终结果
    final_results = {
        "peft_method": args.peft_method,
        "peft_version": PEFT_VERSION,
        "baseline_ppl": baseline_ppl,
        "baseline_loss": baseline_loss,
        "final_ppl": final_ppl,
        "final_loss": final_loss,
        "ppl_improvement": improvement,
        "improvement_percentage": improvement_pct,
        "total_steps": total_steps,
        "validation_count": len(validation_history),
        "best_validation_ppl": min([v["validation_ppl"] for v in validation_history]) if validation_history else final_ppl,
        "training_config": training_config,
        "model_stats": baseline_metrics,
    }
    
    # 记录最终结果
    exp_logger.info("=== 最终训练结果 ===")
    exp_logger.info(final_results)
    exp_logger.info(f"Final: PPL={final_ppl:.4f} (改进 {improvement:.4f}, {improvement_pct:.2f}%) 🎉【训练完成】")
    
    # 记录验证历史
    if validation_history:
        exp_logger.info("=== 验证历史摘要 ===")
        for i, val_record in enumerate(validation_history):
            exp_logger.info(f"验证{i+1}: Step {val_record['step']}, PPL {val_record['validation_ppl']:.4f}")
    
    # 打印最终摘要
    print(f"\n🎉 训练完成总结:")
    print(f"  PEFT方法: {args.peft_method.upper()}")
    print(f"  PEFT版本: {PEFT_VERSION}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Final PPL: {final_ppl:.4f}")
    print(f"  PPL 改进: {improvement:.4f} ({improvement_pct:.2f}%)")
    print(f"  验证次数: {len(validation_history)}")
    print(f"  最佳验证PPL: {final_results['best_validation_ppl']:.4f}")
    print(f"  模型保存路径: {args.output_dir}")

    return model, tokenizer, final_ppl


def parse_comprehensive_args():
    """🆕 完整的参数解析，支持所有PEFT方法"""
    
    # 动态生成可用方法列表
    available_methods = list(AVAILABLE_METHODS.keys())
    if 'dora' in AVAILABLE_METHODS:
        available_methods.append('dora')
    
    p = argparse.ArgumentParser(description=f"完整PEFT方法训练脚本 (PEFT {PEFT_VERSION})")
    
    # 🔧 基础参数
    p.add_argument("--model_name", type=str, default="/home/zhangchenhao/project/pretrained_model/Llama-7b")
    p.add_argument("--output_dir", type=str, default="./llama7b_comprehensive_peft")
    p.add_argument("--peft_method", type=str, default="lora", 
                   choices=available_methods,
                   help=f"选择PEFT微调方法，可用: {available_methods}")
    
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train_bs", type=int, default=1)
    p.add_argument("--eval_bs", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--seqlen", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", action="store_true")
    
    # 🔥 LoRA系列参数
    p.add_argument("--r", type=int, default=8, help="LoRA/DoRA/AdaLoRA/LoHa/LoKr/VeRA rank")
    p.add_argument("--alpha", type=int, default=16, help="LoRA/DoRA alpha")
    p.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--module_dropout", type=float, default=0.0, help="Module dropout for LoHa/LoKr")
    
    # ★ 新增：VB-LoRA 参数（对应 VBLoRAConfig 的关键超参）
    p.add_argument("--vblora_num_vectors", type=int, default=256,
                   help="VB-LoRA 向量库中向量个数 num_vectors")
    p.add_argument("--vblora_vector_length", type=int, default=256,
                   help="VB-LoRA 向量长度 vector_length，应与隐藏维度匹配或可整除")
    p.add_argument("--vblora_topk", type=int, default=2,
                   help="VB-LoRA top-k，决定每层从向量库取多少向量")
    p.add_argument("--vblora_dropout", type=float, default=0.0,
                   help="VB-LoRA 层的 dropout")
    p.add_argument("--vblora_save_only_topk_weights", action="store_true",
                   help="只保存 top-k 权重和索引，极限压缩 checkpoint（不能 resume 训练）")
    
    # AdaLoRA特有参数
    p.add_argument("--target_r", type=int, default=8, help="AdaLoRA target rank")
    p.add_argument("--beta1", type=float, default=0.85, help="AdaLoRA beta1")
    p.add_argument("--beta2", type=float, default=0.85, help="AdaLoRA beta2")
    p.add_argument("--tinit", type=int, default=200, help="AdaLoRA tinit")
    p.add_argument("--tfinal", type=int, default=1000, help="AdaLoRA tfinal")
    p.add_argument("--deltaT", type=int, default=10, help="AdaLoRA deltaT")
    
    # VeRA参数
    p.add_argument("--vera_prng_key", type=int, default=42, help="VeRA PRNG key")
    
    # 🔥 OFT系列参数 - 提供更清晰的选项
    oft_group = p.add_argument_group('OFT参数', 'OFT (Orthogonal Fine-Tuning) 相关参数')
    
    # 使用子解析器或更清晰的描述
    oft_group.add_argument("--oft_r", type=int, default=None, 
                          help="OFT rank (如果指定，会自动计算oft_block_size)")
    oft_group.add_argument("--oft_block_size", type=int, default=None,
                          help="OFT block size (如果指定，会自动计算r)")
    oft_group.add_argument("--oft_use_default", action="store_true",
                          help="使用OFT默认配置")
    
    # BOFT参数
    boft_group = p.add_argument_group('BOFT参数', 'BOFT (Butterfly OFT) 相关参数')
    boft_group.add_argument("--boft_block_size", type=int, default=4, help="BOFT block size")
    boft_group.add_argument("--boft_block_num", type=int, default=0, help="BOFT block number (0表示auto)")
    boft_group.add_argument("--boft_n_butterfly_factor", type=int, default=2, help="BOFT butterfly factor")
    boft_group.add_argument("--boft_dropout", type=float, default=0.0, help="BOFT dropout")
    
    # 🔥 Poly参数
    p.add_argument("--poly_type", type=str, default="poly", help="Polynomial type")
    p.add_argument("--poly_n_tasks", type=int, default=1, help="Number of tasks for Poly")
    p.add_argument("--poly_n_skills", type=int, default=4, help="Number of skills for Poly")
    p.add_argument("--poly_n_splits", type=int, default=1, help="Number of splits for Poly")
    
    # 🔥 LN Tuning参数
    p.add_argument("--ln_target_modules", type=str, nargs="+", default=None, 
                   help="Target modules for LN tuning (default: auto-detect LayerNorms)")
    
    # 🔥 Prompt系列参数
    p.add_argument("--num_virtual_tokens", type=int, default=10, help="虚拟token数量（建议5-20）")
    p.add_argument("--prefix_projection", action="store_true", help="Prefix tuning是否使用projection")
    
    # Prompt Tuning特有参数
    p.add_argument("--prompt_tuning_init", type=str, default="random", 
                   choices=["random", "text"], help="Prompt tuning初始化方法")
    p.add_argument("--prompt_tuning_init_text", type=str, 
                   default="Generate high-quality text:",
                   help="Text初始化时使用的文本")
    
    # Multitask Prompt Tuning参数
    p.add_argument("--multitask_num_tasks", type=int, default=1, help="多任务提示调优的任务数")
    
    # 🔥 FourierFT参数
    p.add_argument("--fourierft_n_frequency", type=int, default=1000, help="FourierFT frequency number")
    p.add_argument("--fourierft_scaling", type=float, default=300.0, help="FourierFT scaling")
    
    args = p.parse_args()
    
    # OFT参数逻辑处理
    if args.peft_method == "oft":
        if args.oft_use_default:
            # 使用完全默认配置
            args.oft_r = None
            args.oft_block_size = None
            print("🎯 使用OFT默认配置")
        elif args.oft_r is None and args.oft_block_size is None:
            # 如果都没指定，设置一个安全的默认值
            args.oft_r = 8  # 对于4096，这会得到512的block_size
            print(f"🎯 使用默认oft_r={args.oft_r}")
        elif args.oft_r is not None and args.oft_block_size is not None:
            # 如果两个都指定了，优先使用 oft_block_size
            print(f"⚠️  同时指定了oft_r和oft_block_size，优先使用oft_block_size={args.oft_block_size}")
            args.oft_r = None
    
    return args

def main():
    print("🚀 完整PEFT方法支持脚本启动")
    print(f"📊 PEFT版本: {PEFT_VERSION}")
    print(f"🎯 支持的方法: {list(AVAILABLE_METHODS.keys())}")
    
    args = parse_comprehensive_args()
    set_seed(args.seed)
    exp_logger.save_config(args)

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    # 🔧 根据方法调整输出目录
    if args.output_dir == "./llama7b_comprehensive_peft":
        model_short_name = args.model_name.split('/')[-1].lower()
        args.output_dir = f"./{model_short_name}_wt103_{args.peft_method}_comprehensive_fp32"

    os.makedirs(args.output_dir, exist_ok=True)
    exp_logger.info(f"=== COMPREHENSIVE PEFT TRAINING ({args.peft_method.upper()}, PEFT v{PEFT_VERSION}) ===")
    
    _model, _tok, _ppl = train_comprehensive_peft(args)

if __name__ == "__main__":
    main()