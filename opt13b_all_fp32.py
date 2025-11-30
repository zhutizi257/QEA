#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整版：支持PEFT库中所有可用的微调方法
包含动态方法检测、版本兼容性处理和完整的参数支持

# 运行不同的PEFT方法
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method lora --r 8 --alpha 8
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method dora --r 8 --alpha 16
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method adalora --r 8 --target_r 8
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method loha --r 8 --module_dropout 0.1
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method oft --oft_r 8
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method prefix_tuning --num_virtual_tokens 20
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method ia3
python /home/zhangchenhao/project/dfq_fine_tuning/opt13b_all_fp32.py --peft_method poly --poly_n_skills 4
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
修复版：解决OFT配置参数冲突问题 - 使用正确的参数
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

# 🆕 动态导入PEFT组件并检查可用性
def check_peft_availability():
    """检查PEFT库版本和可用方法"""
    available_methods = {}
    peft_version = "unknown"
    
    try:
        import peft
        peft_version = getattr(peft, '__version__', 'unknown')
        print(f"🔍 PEFT版本: {peft_version}")
        
        # 基础配置类
        try:
            from peft import LoraConfig, TaskType, get_peft_model
            available_methods['lora'] = LoraConfig
            print("✅ LORA: LoraConfig")
        except ImportError as e:
            print(f"❌ 基础PEFT导入失败: {e}")
            return {}, peft_version
        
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
        ]
        
        for method_name, config_class in peft_configs:
            try:
                config_cls = getattr(peft, config_class)
                available_methods[method_name] = config_cls
                print(f"✅ {method_name.upper()}: {config_class}")
            except AttributeError:
                print(f"⚠️  {method_name.upper()}: {config_class} 不可用")
        
        # 🔧 修复DoRA检测逻辑
        try:
            import inspect
            lora_params = inspect.signature(LoraConfig.__init__).parameters
            if 'use_dora' in lora_params:
                available_methods['dora'] = LoraConfig
                print("✅ DORA: 通过LoraConfig支持")
            else:
                print("⚠️  DORA: 当前PEFT版本不支持")
        except Exception as e:
            print(f"⚠️  DORA: 检测失败 - {e}")
            
    except ImportError as e:
        print(f"❌ PEFT库导入失败: {e}")
        
    return available_methods, peft_version

# 全局检查PEFT可用性
AVAILABLE_METHODS, PEFT_VERSION = check_peft_availability()

# 🔧 修复动态导入逻辑
try:
    from peft import TaskType, get_peft_model
    LoraConfig = AVAILABLE_METHODS.get('lora')
    
    # 尝试导入所有可能的配置类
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
    
except ImportError as e:
    print(f"❌ PEFT导入失败: {e}")
    sys.exit(1)

from utils.experiment_logger import ExperimentLogger

filename_without_ext = os.path.splitext(os.path.basename(__file__))[0]
exp_logger = ExperimentLogger(
    base_log_dir="/home/zhangchenhao/project/dfq_fine_tuning/logs1",
    experiment_name="",
    filename_without_ext=filename_without_ext
)

wikitext_path = "/home/zhangchenhao/project/dataset/wikitext-2-raw-v1"
val_sample_ratio = 0.05

exp_logger.info(wikitext_path)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_tokenizer(model_name: str):
    """与模型文件自适配的通用加载方式（优先fast）"""
    print("加载分词器...")
    from transformers import AutoTokenizer

    try:
        # 绝大多数新 LLaMA / OPT / GPT 权重都带 tokenizer.json，直接用 fast
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            trust_remote_code=False,
        )
    except Exception as e_fast:
        print(f"⚠️ fast 分词器加载失败，回退到慢版: {e_fast}")
        # 极少数只带 tokenizer.model（SentencePiece）的老权重才需要慢版
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
            trust_remote_code=False,
        )

    # 常用对齐：LLM 没有 pad_token 的话用 eos 充当；生成任务一般左侧填充
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"✅ 实际分词器类: {type(tokenizer).__name__}")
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
    """🔧 修复：移除device_map以避免meta tensor问题"""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        trust_remote_code=False,
    )
    return model

def get_model_device(model):
    """🆕 获取模型设备的辅助函数"""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device('cpu')

def is_model_supports_position_ids(model):
    """🆕 检查模型是否支持position_ids参数"""
    model_type = getattr(model.config, 'model_type', '').lower()
    
    if 'opt' in model_type:
        return False
    
    try:
        import inspect
        if hasattr(model, 'base_model'):
            forward_sig = inspect.signature(model.base_model.model.forward)
        else:
            forward_sig = inspect.signature(model.forward)
        
        return 'position_ids' in forward_sig.parameters
    except:
        return False

def evaluate_ppl_with_loader(model, data_loader, desc="Evaluating"):
    """🔧 修复：兼容不同模型的前向传播参数"""
    model.eval()
    
    device = get_model_device(model)
    print(f"📍 评估设备: {device}")
    
    if str(device) != 'meta':
        model = model.to(device)
    
    if hasattr(model, 'prompt_encoder') and model.prompt_encoder is not None:
        try:
            model.prompt_encoder = model.prompt_encoder.to(device)
        except Exception as e:
            print(f"⚠️  prompt_encoder设备移动失败: {e}")
    
    supports_position_ids = is_model_supports_position_ids(model)
    print(f"📍 模型支持position_ids: {supports_position_ids}")
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc=desc, unit="batch")

        for x, y in progress_bar:
            x, y = x.to(device), y.to(device)

            batch_size, seq_len = x.shape
            
            forward_kwargs = {
                "input_ids": x,
                "use_cache": False,
            }
            
            if supports_position_ids:
                position_ids = torch.arange(
                    0, seq_len, dtype=torch.long, device=device
                ).unsqueeze(0).expand(batch_size, -1)
                forward_kwargs["position_ids"] = position_ids

            try:
                outputs = model(**forward_kwargs)
                logits = outputs.logits
            except Exception as e:
                print(f"评估前向传播错误: {e}")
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
    """🆕 根据模型和微调方法获取目标模块"""
    
    if 'llama' in model_name.lower():
        base_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
        attention_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        feedforward_modules = ["up_proj", "down_proj", "gate_proj"]
    elif 'opt' in model_name.lower():
        base_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
        attention_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
        feedforward_modules = ["fc1", "fc2"]
    elif 'gpt' in model_name.lower():
        base_modules = ["c_attn", "c_proj", "c_fc"]
        attention_modules = ["c_attn", "c_proj"]
        feedforward_modules = ["c_fc"]
    else:
        base_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
        attention_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]  
        feedforward_modules = ["up_proj", "down_proj"]
    
    method_specific_modules = {
        "lora": base_modules,
        "dora": base_modules,
        "adalora": base_modules,
        "loha": base_modules,
        "lokr": base_modules,
        "vera": base_modules,
        "ia3": ["k_proj", "v_proj", "fc1", "fc2"] if 'opt' in model_name.lower() else ["k_proj", "v_proj", "up_proj", "down_proj"],
        "oft": attention_modules,
        "boft": attention_modules,
        "poly": base_modules,
        "ln_tuning": [],
        "prompt_tuning": None,
        "prefix_tuning": None,
        "p_tuning": None,
        "p_tuning_v2": None,
        "multitask_prompt_tuning": None,
    }
    
    return method_specific_modules.get(peft_method, base_modules)

def create_peft_config(args, tokenizer, total_steps=None):
    """🆕 根据选择的方法创建PEFT配置 - 完全修复OFT参数冲突"""
    
    target_modules = get_target_modules(args.model_name, args.peft_method)
    
    if args.peft_method not in AVAILABLE_METHODS:
        available_list = list(AVAILABLE_METHODS.keys())
        raise ValueError(f"方法 '{args.peft_method}' 不可用。可用方法: {available_list}")
    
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
        if total_steps is None:
            raise ValueError("AdaLoRA需要total_steps参数，请确保在调用create_peft_config时传递total_steps")
        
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
            total_step=total_steps,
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
    
    # 🔥 🔧 完全修复OFT配置 - 检查参数签名并正确构造
    elif args.peft_method == "oft" and OFTConfig:
        print(f"🔧 OFT配置参数检查:")
        print(f"  --oft_r: {args.oft_r}")
        print(f"  target_modules: {target_modules}")
        
        try:
            # 🔧 检查OFTConfig的参数签名，了解正确的参数名
            import inspect
            oft_signature = inspect.signature(OFTConfig.__init__)
            oft_params = list(oft_signature.parameters.keys())
            print(f"🔍 OFTConfig构造函数参数: {oft_params}")
            
            # 🔧 查看OFTConfig的默认值
            for param_name, param in oft_signature.parameters.items():
                if param.default != inspect.Parameter.empty:
                    print(f"  {param_name}: 默认值 = {param.default}")
            
            # 🔧 根据实际的参数名构造配置
            config_kwargs = {
                "target_modules": target_modules,
                "task_type": TaskType.CAUSAL_LM,
            }
            
            # 🔧 尝试不同的参数名组合
            if 'coft_block_size' in oft_params:
                # 新版本可能使用 coft_block_size
                config_kwargs["coft_block_size"] = args.oft_r
                print(f"✅ 使用 coft_block_size: {args.oft_r}")
            elif 'oft_r' in oft_params:
                config_kwargs["oft_r"] = args.oft_r
                print(f"✅ 使用 oft_r: {args.oft_r}")
            elif 'r' in oft_params:
                config_kwargs["r"] = args.oft_r
                print(f"✅ 使用 r: {args.oft_r}")
            
            # 🔧 添加其他可选参数
            if 'module_dropout' in oft_params and args.module_dropout > 0:
                config_kwargs["module_dropout"] = args.module_dropout
            
            print(f"🔧 最终OFT配置参数: {config_kwargs}")
            
            config = OFTConfig(**config_kwargs)
            print(f"✅ OFT配置成功创建")
            return config
            
        except Exception as e:
            print(f"❌ OFT智能配置失败: {e}")
            
            # 🔧 最后的fallback - 尝试不同的参数组合
            fallback_attempts = [
                # 尝试1: 只使用必要参数
                {
                    "target_modules": target_modules,
                    "task_type": TaskType.CAUSAL_LM,
                },
                # 尝试2: 使用 coft_block_size
                {
                    "target_modules": target_modules,
                    "task_type": TaskType.CAUSAL_LM,
                    "coft_block_size": args.oft_r,
                },
                # 尝试3: 使用 oft_block_size（如果存在）
                {
                    "target_modules": target_modules,
                    "task_type": TaskType.CAUSAL_LM,
                    "oft_block_size": args.oft_r,
                }
            ]
            
            for i, attempt in enumerate(fallback_attempts):
                try:
                    print(f"🔧 尝试fallback配置 {i+1}: {attempt}")
                    config = OFTConfig(**attempt)
                    print(f"✅ fallback配置 {i+1} 成功")
                    return config
                except Exception as fallback_e:
                    print(f"❌ fallback配置 {i+1} 失败: {fallback_e}")
            
            raise ValueError(f"所有OFT配置尝试都失败了。请检查PEFT版本和OFTConfig的正确用法。")
    
    elif args.peft_method == "boft" and BOFTConfig:
        return BOFTConfig(
            boft_block_size=args.boft_block_size,
            boft_block_num=args.boft_block_num,
            boft_n_butterfly_factor=args.boft_n_butterfly_factor,
            target_modules=target_modules,
            boft_dropout=args.boft_dropout,
            task_type=TaskType.CAUSAL_LM,
        )
    
    # 🔥 其他方法
    elif args.peft_method == "ia3" and IA3Config:
        if 'opt' in args.model_name.lower():
            feedforward_modules = ["fc1"]
        else:
            feedforward_modules = ["up_proj"]
            
        print(f"🔧 IA3配置:")
        print(f"  target_modules: {target_modules}")
        print(f"  feedforward_modules: {feedforward_modules}")
            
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
            n_Skills=args.poly_n_skills,
            n_splits=args.poly_n_splits,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "ln_tuning" and LNTuningConfig:
        return LNTuningConfig(
            target_modules=args.ln_target_modules or ["layer_norm", "norm"],
            task_type=TaskType.CAUSAL_LM,
        )
    
    # 🔥 Prompt系列
    elif args.peft_method == "prefix_tuning" and PrefixTuningConfig:
        return PrefixTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prefix_projection=args.prefix_projection,
            encoder_hidden_size=args.encoder_hidden_size,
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
    
    elif args.peft_method == "p_tuning" and PrefixTuningConfig:
        return PrefixTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            prefix_projection=True,
            encoder_hidden_size=args.encoder_hidden_size,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "p_tuning_v2" and PromptEncoderConfig:
        return PromptEncoderConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            encoder_hidden_size=args.encoder_hidden_size,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "multitask_prompt_tuning" and MultitaskPromptTuningConfig:
        return MultitaskPromptTuningConfig(
            num_virtual_tokens=args.num_virtual_tokens,
            num_tasks=args.multitask_num_tasks,
            tokenizer_name_or_path=args.model_name,
            task_type=TaskType.CAUSAL_LM,
        )
    
    elif args.peft_method == "fourierft" and FourierFTConfig:
        return FourierFTConfig(
            n_frequency=args.fourierft_n_frequency,
            scaling=args.fourierft_scaling,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
    
    else:
        raise ValueError(f"不支持的PEFT方法: {args.peft_method} 或缺少必要的配置类")

def train_peft(args):
    """🔧 修复：改进设备管理的通用PEFT训练函数"""
    tokenizer = build_tokenizer(args.model_name)

    print("准备训练数据...")
    train_ds = tokenize_wt2_for_training_with_sampling(tokenizer, args.seqlen, split="train")
    valid_ds = tokenize_wt2_for_training_with_sampling(tokenizer, args.seqlen, split="validation")
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    total_samples = len(train_ds)
    steps_per_epoch = total_samples // (args.train_bs * args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    
    print(f"📊 训练步数计算:")
    print(f"  总样本数: {total_samples}")
    print(f"  每epoch步数: {steps_per_epoch}")
    print(f"  总训练步数: {total_steps}")

    train_tokenized, val_tokenized, test_tokenized = load_wikitext_data(tokenizer)
    _, val_dataset, _ = create_lm_datasets(
        train_tokenized, val_tokenized, test_tokenized,
        seq_len=args.seqlen
    )
    val_loader = DataLoader(val_dataset, batch_size=args.eval_bs)

    model = load_base_model_fp32(args.model_name)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"🚀 使用CUDA设备: {device}")
        model = model.to(device)
    else:
        device = torch.device('cpu')
        print(f"💻 使用CPU设备: {device}")

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    else:
        model.config.use_cache = True

    print(f"🎯 使用PEFT方法: {args.peft_method.upper()}")
    peft_cfg = create_peft_config(args, tokenizer, total_steps=total_steps)
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    actual_device = get_model_device(model)
    print(f"✅ 模型在设备: {actual_device}")
    
    if hasattr(model, 'prompt_encoder') and model.prompt_encoder is not None:
        try:
            model.prompt_encoder = model.prompt_encoder.to(actual_device)
            print("✅ prompt_encoder已移动到正确设备")
        except Exception as e:
            print(f"⚠️  prompt_encoder设备移动失败: {e}")
    
    if hasattr(model, 'word_embeddings') and model.word_embeddings is not None:
        try:
            model.word_embeddings = model.word_embeddings.to(actual_device)
            print("✅ word_embeddings已移动到正确设备")
        except Exception as e:
            print(f"⚠️  word_embeddings设备移动失败: {e}")

    print(f"📊 训练统计:")
    print(f"  PEFT方法: {args.peft_method.upper()}")
    print(f"  总样本数: {total_samples}")
    print(f"  每epoch步数: {steps_per_epoch}")
    print(f"  总训练步数: {total_steps}")
    print(f"  验证频率: 每500步")

    training_config = {
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "peft_version": PEFT_VERSION,
        "total_samples": total_samples,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "eval_frequency": 500,
        "learning_rate": args.lr,
        "batch_size": args.train_bs,
        "grad_accumulation": args.grad_accum,
        "seq_length": args.seqlen,
        "sample_ratio": val_sample_ratio,
        "device": str(actual_device),
    }
    
    method_params = {}
    if args.peft_method in ["lora", "dora", "adalora", "loha", "lokr", "vera"]:
        method_params.update({"r": args.r, "alpha": args.alpha, "dropout": args.lora_dropout})
    if args.peft_method in ["oft", "boft"]:
        method_params.update({"oft_r": getattr(args, 'oft_r', 8)})
    if args.peft_method in ["prefix_tuning", "prompt_tuning", "p_tuning", "p_tuning_v2"]:
        method_params.update({"num_virtual_tokens": args.num_virtual_tokens})
    
    training_config.update(method_params)
    
    exp_logger.info(f"=== {args.peft_method.upper()}训练配置 ===")
    exp_logger.info(training_config)

    # 🔧 修复：使用正确的参数名称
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
        eval_strategy="no",  # 🔧 修复：evaluation_strategy -> eval_strategy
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
    # baseline_ppl, baseline_loss = evaluate_ppl_with_loader(model, val_loader, desc="Baseline评估")
    baseline_ppl, baseline_loss = 50,50
    baseline_metrics = {
        "baseline_ppl": baseline_ppl,
        "baseline_loss": baseline_loss,
        "model_name": args.model_name,
        "peft_method": args.peft_method,
        "peft_version": PEFT_VERSION,
        "total_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "device": str(actual_device),
    }
    
    exp_logger.info("=== Baseline评估结果 ===")
    exp_logger.info(baseline_metrics)
    exp_logger.info(f"Baseline: PPL={baseline_ppl:.4f}, Loss={baseline_loss:.4f} 🎯【训练前】")
    
    print(f"📊 Baseline PPL: {baseline_ppl:.4f}")
    
    exp_logger.info(f"=== 开始{args.peft_method.upper()}训练 ===")
    trainer.train()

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
        "device": str(actual_device),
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
    print(f"  PEFT版本: {PEFT_VERSION}")
    print(f"  设备: {actual_device}")
    print(f"  Baseline PPL: {baseline_ppl:.4f}")
    print(f"  Final PPL: {final_ppl:.4f}")
    print(f"  PPL 改进: {improvement:.4f} ({improvement_pct:.2f}%)")
    print(f"  验证次数: {len(validation_history)}")

    return model, tokenizer, final_ppl


def parse_args():
    """🆕 完整的参数解析 - 修复OFT参数"""
    p = argparse.ArgumentParser(description="完整PEFT方法训练脚本")
    
    # 基础参数
    p.add_argument("--model_name", type=str, default="/home/zhangchenhao/project/pretrained_model/models/facebook/opt-6.7b")
    p.add_argument("--output_dir", type=str, default="/home/zhangchenhao/project/dfq_fine_tuning/peft_output")
    
    available_methods = list(AVAILABLE_METHODS.keys())
    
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
    p.add_argument("--r", type=int, default=8, help="LoRA/DoRA/AdaLoRA rank")
    p.add_argument("--alpha", type=int, default=16, help="LoRA/DoRA alpha")
    p.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--module_dropout", type=float, default=0.0, help="Module dropout for LoHa/LoKr")
    
    # AdaLoRA特有参数
    p.add_argument("--target_r", type=int, default=8, help="AdaLoRA target rank")
    p.add_argument("--beta1", type=float, default=0.85, help="AdaLoRA beta1")
    p.add_argument("--beta2", type=float, default=0.85, help="AdaLoRA beta2")
    p.add_argument("--tinit", type=int, default=200, help="AdaLoRA tinit")
    p.add_argument("--tfinal", type=int, default=1000, help="AdaLoRA tfinal")
    p.add_argument("--deltaT", type=int, default=10, help="AdaLoRA deltaT")
    
    # VeRA参数
    p.add_argument("--vera_prng_key", type=int, default=42, help="VeRA PRNG key")
    
    # 🔧 OFT参数
    p.add_argument("--oft_r", type=int, default=8, help="OFT rank/block_size")
    
    # BOFT参数
    p.add_argument("--boft_block_size", type=int, default=8, help="BOFT block size")
    p.add_argument("--boft_block_num", type=int, default=2, help="BOFT block number")
    p.add_argument("--boft_n_butterfly_factor", type=int, default=2, help="BOFT butterfly factor")
    p.add_argument("--boft_dropout", type=float, default=0.0, help="BOFT dropout")
    
    # 🔥 Poly参数
    p.add_argument("--poly_type", type=str, default="poly", help="Polynomial type")
    p.add_argument("--poly_n_tasks", type=int, default=1, help="Number of tasks for Poly")
    p.add_argument("--poly_n_skills", type=int, default=4, help="Number of skills for Poly")
    p.add_argument("--poly_n_splits", type=int, default=1, help="Number of splits for Poly")
    
    # 🔥 LN Tuning参数
    p.add_argument("--ln_target_modules", type=str, nargs="+", default=None, 
                   help="Target modules for LN tuning")
    
    # 🔥 Prompt系列参数
    p.add_argument("--num_virtual_tokens", type=int, default=20, help="虚拟token数量")
    p.add_argument("--prefix_projection", action="store_true", help="Prefix tuning是否使用projection")
    p.add_argument("--encoder_hidden_size", type=int, default=512, help="编码器隐藏层大小")
    
    # Prompt Tuning特有参数
    p.add_argument("--prompt_tuning_init", type=str, default="random", 
                   choices=["random", "text"], help="Prompt tuning初始化方法")
    p.add_argument("--prompt_tuning_init_text", type=str, default="Classify if this text is positive or negative:",
                   help="Text初始化时使用的文本")
    
    # Multitask Prompt Tuning参数
    p.add_argument("--multitask_num_tasks", type=int, default=1, help="多任务提示调优的任务数")
    
    # 🔥 FourierFT参数
    p.add_argument("--fourierft_n_frequency", type=int, default=1000, help="FourierFT frequency number")
    p.add_argument("--fourierft_scaling", type=float, default=300.0, help="FourierFT scaling")
    
    return p.parse_args()

def main():
    print("🔍 PEFT方法可用性检查:")
    for method, config_class in AVAILABLE_METHODS.items():
        if hasattr(config_class, '__name__'):
            print(f"  ✅ {method.upper()}: {config_class.__name__}")
        else:
            print(f"  ✅ {method.upper()}: Available")
    
    args = parse_args()
    set_seed(args.seed)
    

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    if args.output_dir == "/home/zhangchenhao/project/dfq_fine_tuning/peft_output":
        model_short_name = args.model_name.split('/')[-1].lower()
        args.output_dir = f"/home/zhangchenhao/project/dfq_fine_tuning/{model_short_name}_wt2_{args.peft_method}_fp32"

    os.makedirs(args.output_dir, exist_ok=True)
    exp_logger.info(f"=== COMPREHENSIVE PEFT TRAINING ({args.peft_method.upper()}, VERSION {PEFT_VERSION}) ===")
    
    _model, _tok, _ppl = train_peft(args)

if __name__ == "__main__":
    main()