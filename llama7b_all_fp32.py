#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修正版：基于工作版本，添加多种PEFT方法支持
保持简单有效的设备管理策略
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
sys.path.append(os.path.join(os.getcwd(), "peft/src/"))

# 🔧 动态导入PEFT组件
try:
    from peft import (
        LoraConfig, 
        PrefixTuningConfig,
        PromptTuningConfig,
        get_peft_model,
        TaskType
    )
    PEFT_AVAILABLE = True
    print("✅ PEFT库导入成功")
except ImportError as e:
    print(f"❌ PEFT库导入失败: {e}")
    PEFT_AVAILABLE = False

from utils.experiment_logger import ExperimentLogger

filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
exp_logger = ExperimentLogger(
    base_log_dir="/home/zhangchenhao/project/dfq_fine_tuning/logs",
    experiment_name="",
    filename_without_ext=filename_without_ext
)

wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-103-raw-v1"
val_sample_ratio = 0.05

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
        device_map="auto",  # 🔧 保持你的工作配置
        trust_remote_code=False,
    )
    return model

def evaluate_ppl_with_loader(model, data_loader, desc="Evaluating"):
    """🔧 保持与你的工作版本完全一致"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc=desc, unit="batch")

        for x, y in progress_bar:
            x, y = x.to(model.device), y.to(model.device)  # 🔧 保持你的工作逻辑

            # 生成position_ids
            batch_size, seq_len = x.shape
            position_ids = torch.arange(
                0, seq_len, dtype=torch.long, device=x.device
            ).unsqueeze(0).expand(batch_size, -1)

            try:
                outputs = model(
                    input_ids=x,
                    position_ids=position_ids,
                    use_cache=False,
                )
                logits = outputs.logits
            except Exception as e:
                print(f"评估前向传播错误: {e}")
                # 🔧 fallback逻辑：不使用position_ids（兼容更多模型）
                try:
                    outputs = model(input_ids=x, use_cache=False)
                    logits = outputs.logits
                except Exception as e2:
                    print(f"Fallback也失败: {e2}")
                    outputs = model(x)
                    logits = outputs.logits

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

def get_target_modules(model_name: str, peft_method: str):
    """🆕 根据模型获取目标模块"""
    
    if 'llama' in model_name.lower():
        base_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    elif 'opt' in model_name.lower():
        base_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    elif 'gpt' in model_name.lower():
        base_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        # 默认使用LLaMA格式
        base_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    
    return base_modules

def create_peft_config(args, tokenizer):
    """🆕 创建PEFT配置"""
    
    if not PEFT_AVAILABLE:
        raise ImportError("PEFT库未正确安装")
    
    target_modules = get_target_modules(args.model_name, args.peft_method)
    
    if args.peft_method == "lora":
        return LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "prefix_tuning":
        return PrefixTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prefix_projection=args.prefix_projection,
            encoder_hidden_size=args.encoder_hidden_size,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "prompt_tuning":
        return PromptTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prompt_tuning_init=args.prompt_tuning_init,
            prompt_tuning_init_text=args.prompt_tuning_init_text,
            tokenizer_name_or_path=args.model_name,
            task_type=TaskType.CAUSAL_LM,
        )
    
    else:
        raise ValueError(f"不支持的PEFT方法: {args.peft_method}")

def train_peft(args):
    """🔧 基于你的工作版本，支持多种PEFT方法"""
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
    model = load_base_model_fp32(args.model_name)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    # 🆕 创建PEFT配置并应用
    print(f"🎯 使用PEFT方法: {args.peft_method.upper()}")
    peft_cfg = create_peft_config(args, tokenizer)
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    total_samples = len(train_ds)
    steps_per_epoch = total_samples // (args.train_bs * args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    
    print(f"📊 训练统计:")
    print(f"  PEFT方法: {args.peft_method.upper()}")
    print(f"  总样本数: {total_samples}")
    print(f"  每epoch步数: {steps_per_epoch}")
    print(f"  总训练步数: {total_steps}")
    print(f"  验证频率: 每500步")

    training_config = {
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "total_samples": total_samples,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "eval_frequency": 500,
        "learning_rate": args.lr,
        "batch_size": args.train_bs,
        "grad_accumulation": args.grad_accum,
        "seq_length": args.seqlen,
        "sample_ratio": val_sample_ratio,
    }
    
    # 添加方法特定参数
    if args.peft_method == "lora":
        training_config.update({
            "lora_r": args.r,
            "lora_alpha": args.alpha,
            "lora_dropout": args.lora_dropout,
        })
    elif args.peft_method in ["prefix_tuning", "prompt_tuning"]:
        training_config.update({
            "num_virtual_tokens": args.num_virtual_tokens,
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
        evaluation_strategy="no",
        save_strategy="no",
        save_safetensors=False,
        bf16=False,
        fp16=False,
        tf32=False,
        dataloader_pin_memory=True,
        report_to="none",
    )

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    validation_callback = ValidationCallback(val_loader, tokenizer, eval_steps=500)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        callbacks=[validation_callback],
    )
    
    print("🔍 计算训练前的baseline PPL...")
    baseline_ppl, baseline_loss = evaluate_ppl_with_loader(model, val_loader, desc="Baseline评估")
    
    baseline_metrics = {
        "baseline_ppl": baseline_ppl,
        "baseline_loss": baseline_loss,
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "total_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    
    exp_logger.info("=== Baseline评估结果 ===")
    exp_logger.info(baseline_metrics)
    exp_logger.info(f"Baseline: PPL={baseline_ppl:.4f}, Loss={baseline_loss:.4f} 🎯【训练前】")
    
    print(f"📊 Baseline PPL: {baseline_ppl:.4f}")
    
    exp_logger.info(f"=== 开始{args.peft_method.upper()}训练 ===")
    trainer.train()

    # 保存模型
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=False)
    tokenizer.save_pretrained(args.output_dir)

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    print("🔍 最终评估...")
    test_loader = DataLoader(create_lm_datasets(train_tokenized, val_tokenized, test_tokenized, seq_len=args.seqlen)[2], 
                           batch_size=args.eval_bs)
    
    final_ppl, final_loss = evaluate_ppl_with_loader(model, test_loader, desc="最终测试评估")
    
    improvement = baseline_ppl - final_ppl
    improvement_pct = (improvement / baseline_ppl) * 100
    
    validation_history = validation_callback.get_validation_history()
    
    final_results = {
        "peft_method": args.peft_method,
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
    }
    
    exp_logger.info("=== 最终训练结果 ===")
    exp_logger.info(final_results)
    exp_logger.info(f"Final: PPL={final_ppl:.4f} (改进 {improvement:.4f}, {improvement_pct:.2f}%) 🎉【训练完成】")
    
    if validation_history:
        exp_logger.info("=== 验证历史摘要 ===")
        for i, val_record in enumerate(validation_history):
            exp_logger.info(f"验证{i+1}: Step {val_record['step']}, PPL {val_record['validation_ppl']:.4f}")
    
    print(f"📊 最终结果:")
    print(f"  PEFT方法: {args.peft_method.upper()}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Final PPL: {final_ppl:.4f}")
    print(f"  PPL 改进: {improvement:.4f} ({improvement_pct:.2f}%)")
    print(f"  验证次数: {len(validation_history)}")

    return model, tokenizer, final_ppl

def parse_args():
    p = argparse.ArgumentParser(description="基于工作版本的多PEFT方法训练脚本")
    p.add_argument("--model_name", type=str, default="/home/zhangchenhao/project/pretrained_model/Llama-7b")
    p.add_argument("--output_dir", type=str, default="./llama7b_wt2_peft_fp32")
    
    # 🆕 PEFT方法选择
    p.add_argument("--peft_method", type=str, default="prompt_tuning", 
                   choices=["lora", "prefix_tuning", "prompt_tuning"],
                   help="选择PEFT微调方法")
    
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--train_bs", type=int, default=1)
    p.add_argument("--eval_bs", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--seqlen", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_ckpt", action="store_true")
    
    # LoRA参数
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    
    # Prefix/Prompt Tuning参数
    p.add_argument("--num_virtual_tokens", type=int, default=20)
    p.add_argument("--prefix_projection", action="store_true")
    p.add_argument("--encoder_hidden_size", type=int, default=512)
    p.add_argument("--prompt_tuning_init", type=str, default="random", choices=["random", "text"])
    p.add_argument("--prompt_tuning_init_text", type=str, default="Classify if this text is positive or negative:")
    
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    # 🔧 根据方法调整输出目录
    if args.output_dir == "./llama7b_wt2_peft_fp32":
        model_short_name = args.model_name.split('/')[-1].lower()
        args.output_dir = f"./{model_short_name}_wt2_{args.peft_method}_fp32"

    os.makedirs(args.output_dir, exist_ok=True)
    exp_logger.info(f"=== TRAIN+EVAL ({args.peft_method.upper()}, STRICT FP32, WITH SAMPLING & VALIDATION LOGGING) ===")
    
    _model, _tok, _ppl = train_peft(args)

if __name__ == "__main__":
    main()
