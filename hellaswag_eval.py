# ok
import copy
import json
import os
import re
import sys
import argparse

import torch
import torch.nn as nn
import warnings

sys.path.append(os.path.join(os.getcwd(), "peft/src/"))

from tqdm import tqdm
from transformers import GenerationConfig, LlamaForCausalLM, LlamaTokenizer, AutoModelForCausalLM, AutoTokenizer
from transformers import AutoConfig

from frame import (
    SoftToHardRouter,
    QuantumMoEFFN,
    QuantumFFN,
    QuantumTransformerLayer,
    FastBatchQuantumAttention,
    SequenceLevelQuantumAttention,
    EfficientLocalQuantumAttention,
    HybridQuantumLayer,
    Framework,
)

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass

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

            # 加载基础模型，添加设备参数
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                config=config, 
                torch_dtype=torch.float16,
                device_map="auto",  # 自动设备分配
                **kwargs
            )

            print("⚠️  注意: 量子组件需要手动重建")
            print("   请使用原始代码中的 Framework 类来完整加载量子模型")

            return model

        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise e


def main(
        load_8bit: bool = False,
        base_model: str = "",
        lora_weights: str = "tloen/alpaca-lora-7b",
        share_gradio: bool = False,
):
    args = parse_args()

    def evaluate(
        instructions,
        input=None,
        temperature=0.0,      # ← 改为 0
        top_p=1.0,            # ← 改为 1
        top_k=0,              # ← 改为 0 (等价于不用 top-k)
        num_beams=1,          # ← 改为 1
        max_new_tokens=6,     # ← 够生成 “ending2”，又防止啰嗦
        only_label=True,      # ← 新增：直接返回label
        **kwargs,
    ):
        prompts = [generate_prompt(instr, input, args.dataset) for instr in instructions]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        input_length = input_ids.shape[1]

        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            do_sample=False,    # ← 关键：关闭采样
            **kwargs,
        )
        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=False,
                max_new_tokens=max_new_tokens,
            )

        new_tokens = generation_output.sequences[:, input_length:]
        raw_outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        raw_outputs = [o.strip() for o in raw_outputs]

        if only_label:
            # 直接抽取成标准化的 label
            return [extract_answer(args, o) for o in raw_outputs]
        else:
            return raw_outputs



    save_file = f'experiment/{args.model}-{args.adapter}-{args.dataset}.json'
    create_dir('experiment/')

    dataset = load_data(args)
    batches = create_batch(dataset, args.batch_size)
    tokenizer, model = load_model(args)
    total = len(batches)
    correct = 0
    current = 0
    output_data = []
    pbar = tqdm(total=total)
    for idx, batch in enumerate(batches):
        current += len(batch)
        instructions = [data.get('instruction') for data in batch]

        # outputs = evaluate(instructions)
        
        USE_ACC_NORM = True   # True 用 acc_norm（推荐，和 lm-eval 一致）；False 用原始 logprob（acc）
        norm_mode = "bytes" if USE_ACC_NORM else "none"

        outputs = []
        for instr in instructions:
            stem, endings = parse_mc_from_instruction(instr)
            best_idx, _ = score_candidates_by_ll(
                stem=stem,
                endings=endings,
                tokenizer=tokenizer,
                model=model,
                device=device,
                normalize=norm_mode,
            )
            outputs.append(f"ending{best_idx+1}")  # 统一成你的标签风格


        for data, output in zip(batch, outputs):
            label = data.get('answer')
            flag = False
            # predict = extract_answer(args, output)
            # predict = output  # evaluate 已经返回了标签
            
            predict = output
            
            print("模型输出（标签）")
            print(output)

            if label == predict:
                correct += 1
                flag = True
            new_data = copy.deepcopy(data)
            new_data['output_pred'] = output
            new_data['pred'] = predict
            new_data['flag'] = flag
            output_data.append(new_data)
            print()
            print()
            print("当前测试样本的指令/问题,显示模型需要回答的具体问题")
            print(data["instruction"])
            print("模型对单个指令的完整回答")
            print(output)
            print("预测结果打印")
            print('prediction:', predict)
            print("标准答案打印")
            print('label:', label)
        print('---------------')
        print("进度和准确率")
        print(f'\rtest:{idx + 1}/{total} | accuracy {correct}  {correct / current}')
        print('---------------')
        with open(save_file, 'w+') as f:
            json.dump(output_data, f, indent=4)
        pbar.update(1)
    pbar.close()
    print('\n')
    print('test finished')


def create_dir(dir_path):
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)
    return


def answer_format_by_dataset(dataset: str):
    if dataset == "boolq":
        return ["true", "false"]
    if dataset == "piqa":
        return [f"solution{i}" for i in range(1, 3)]
    if dataset == "hellaswag":
        return [f"ending{i}" for i in range(1, 5)]
    if dataset == "winogrande":
        return [f"option{i}" for i in range(1, 3)]
    if dataset in ["social_i_qa"]:
        return [f"answer{i}" for i in range(1, 4)]
    if dataset in ["ARC-Challenge", "ARC-Easy", "openbookqa"]:
        return [f"answer{i}" for i in range(1, 5)]
    return []

def generate_prompt(instruction, input=None, dataset="hellaswag"):
    labels = answer_format_by_dataset(dataset)
    fmt = "/".join(labels) if labels else "true/false"
    base = (
        f"{instruction}\n\n"
        f"Answer format: {fmt}\n\n"
        "Rules:\n"
        "- Reply with EXACTLY one label from above.\n"
        "- Lowercase only, no spaces, no punctuation, no explanations.\n"
        f"- Example valid answers: {fmt}.\n\n"
        "Answer:"
    )
    return f"{base}\n{input}" if input else base


def load_data(args) -> list:
    """
    read data from dataset file
    Args:
        args:

    Returns:

    """
    file_path = f'dataset/{args.dataset}/test.json'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"can not find dataset file : {file_path}")
    json_data = json.load(open(file_path, 'r'))
    return json_data


def create_batch(dataset, batch_size):
    batches = []
    num_batch = len(dataset)//batch_size if len(dataset) % batch_size == 0 else len(dataset)//batch_size + 1
    for i in range(num_batch):
        batch = dataset[i*batch_size: min((i+1)*batch_size, len(dataset))]
        batches.append(batch)
    return batches

def parse_args():
    parser = argparse.ArgumentParser(description='Model evaluation script')
    
    # parser.add_argument('--dataset', 
    #                     choices=["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Challenge", "ARC-Easy", "openbookqa"],
    #                     default="hellaswag",
    #                     help='Dataset to evaluate on (default: boolq)')
    parser.add_argument('--dataset', 
                        choices=["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Challenge", "ARC-Easy", "openbookqa"],
                        default="hellaswag",
                        help='Dataset to evaluate on (default: boolq)')
    
    parser.add_argument('--model', 
                        choices=['LLaMA-7B', "LLaMA-13B",'BLOOM-7B', 'GPT-j-6B'], 
                        default='LLaMA-7B',
                        help='Model to use (default: LLaMA-7B)')
    
    parser.add_argument('--adapter', 
                        choices=['LoRA', 'AdapterP', 'AdapterH', 'Parallel'],
                        default='LoRA',
                        help='Adapter type (default: LoRA)')
    
    parser.add_argument('--base_model', 
                        default='/home/zhangchenhao/project/pretrained_model/Llama-7b',
                        help='Path to base model (default: ./models/llama-7b-hf)')
    
    parser.add_argument('--lora_weights', 
                        default='./lora-weights',
                        help='Path to LoRA weights (default: ./lora-weights)')
    
    parser.add_argument('--batch_size', 
                        type=int, 
                        default=8,
                        help='Batch size for evaluation (default: 8)')
    
    parser.add_argument('--load_8bit', 
                        action='store_true', 
                        default=False,
                        help='Load model in 8bit mode (default: False)')

    return parser.parse_args()


def load_model(args) -> tuple:
    """
    load tuned model
    Args:
        args:

    Returns:
        tuple(tokenizer, model)
    """
    base_model = args.base_model
    if not base_model:
        raise ValueError(f'can not find base model name by the value: {args.model}')
    lora_weights = args.lora_weights
    if not lora_weights:
        raise ValueError(f'can not find lora weight, the value is: {lora_weights}')

    load_8bit = args.load_8bit
    if "LLaMA" in args.model:
        tokenizer = LlamaTokenizer.from_pretrained(base_model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = (
        0  # unk. we want this to be different from the eos token
    )
    if device == "cuda":
        print("这是cuda这是cuda这是cuda这是cuda这是cuda这是cuda这是cuda")
        # model = AutoModelForCausalLM.from_pretrained(
        #     base_model,
        #     load_in_8bit=load_8bit,
        #     torch_dtype=torch.float16,
        #     device_map="auto",
        #     trust_remote_code=True,
        # ) # fix zwq
        
        model = QuantumEnhancedModel.from_pretrained("/home/zhangchenhao/project/dfq_fine_tuning/trained_models/test/checkpoint-130000")
        model = model.to("cuda")
        
        model.eval()

        # config = AutoConfig.from_pretrained(base_model)
        # model = AutoModelForCausalLM.from_pretrained(
        #     base_model,
        #     config=config,
        #     torch_dtype=torch.float32,  # 强制float32
        # )
        # model = model.to("cuda")

        # model = PeftModel.from_pretrained(
        #     model,
        #     lora_weights,
        #     torch_dtype=torch.float16,
        #     device_map={"":0}
        # )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, device_map={"": device}, low_cpu_mem_usage=True
        )

        # unwind broken decapoda-research config
        model.config.pad_token_id = tokenizer.pad_token_id = 0  # unk
        model.config.bos_token_id = 1
        model.config.eos_token_id = 2

        if not load_8bit:
            model.half()  # seems to fix bugs for some users.

        model.eval()
        if torch.__version__ >= "2" and sys.platform != "win32":
            model = torch.compile(model)

    return tokenizer, model


def load_instruction(args) -> str:
    instruction = ''
    if not instruction:
        raise ValueError('instruct not initialized')
    return instruction


def _pick_from_base(s: str, base: str, nmax: int) -> str:
    # 统一小写并去空白，兼容 "Ending 1" / "Ending: 1" / "Ending1"
    s1 = re.sub(r'\s+', '', s.lower())
    m = re.search(fr'{re.escape(base)}([1-{nmax}])', s1)
    if m:
        return f"{base}{m.group(1)}"
    # 次优匹配：允许中间有空格或符号（防极端情况）
    m2 = re.search(fr'{re.escape(base)}\s*[-:]?\s*([1-{nmax}])', s, re.IGNORECASE)
    if m2:
        return f"{base}{m2.group(1)}".lower()
    return ""

def extract_answer(args, sentence: str) -> str:
    dataset = args.dataset
    s = sentence.strip()

    if dataset == 'boolq':
        m = re.search(r'\b(true|false)\b', s, re.IGNORECASE)
        return m.group(1).lower() if m else ""

    if dataset == 'piqa':
        ans = _pick_from_base(s, 'solution', 2)
        return ans

    if dataset in ['social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa']:
        ans = _pick_from_base(s, 'answer', 5)
        return ans

    if dataset == 'hellaswag':
        ans = _pick_from_base(s, 'ending', 4)
        return ans

    if dataset == 'winogrande':
        ans = _pick_from_base(s, 'option', 2)
        return ans

    return ""


# —— 解析 HellaSwag 风格 instruction，抽出题干 & 4 个候选 —— #
def parse_mc_from_instruction(instruction: str):
    """
    返回: stem(str), endings(list[str], 长度=4)
    兼容:
      Ending1: xxx
      Ending 1: xxx
      ENDING1: xxx
    并把 'Answer format: ...' 尾巴从题干里去掉
    """
    # 标准化换行
    s = instruction.replace('\r\n', '\n')

    # 先切掉末尾 Answer format 段
    s = re.split(r'\n\s*Answer\s*format\s*:', s, flags=re.IGNORECASE)[0]

    # 捕获四个 Ending 段
    # 非贪婪匹配每段内容，直到下一个 Ending 或文本结束
    pat = re.compile(
        r'Ending\s*1\s*:\s*(.+?)\s*'
        r'Ending\s*2\s*:\s*(.+?)\s*'
        r'Ending\s*3\s*:\s*(.+?)\s*'
        r'Ending\s*4\s*:\s*(.+?)\s*$',
        flags=re.IGNORECASE | re.DOTALL
    )
    m = pat.search(s)
    if not m:
        # 有些题目换行或额外空白不同，退一步分块再拼
        chunks = re.split(r'\n\s*Ending\s*\d\s*:\s*', s, flags=re.IGNORECASE)
        # chunks[0] 是题干（含 "Please choose..."）
        endings_text = re.findall(r'Ending\s*\d\s*:\s*(.+)', s, flags=re.IGNORECASE | re.DOTALL)
        endings_text = [e.strip() for e in endings_text][:4]
        stem = chunks[0].strip()
        if len(endings_text) != 4:
            raise ValueError("无法从 instruction 解析出 4 个 endings")
        return stem, endings_text

    endings = [m.group(i).strip() for i in range(1, 5)]
    # 题干 = 从文本开始到 Ending1 之前
    stem = re.split(r'\n\s*Ending\s*1\s*:\s*', s, flags=re.IGNORECASE)[0].strip()
    return stem, endings


# —— 对每个候选做 loglikelihood 打分（lm-eval 风格） —— #
@torch.no_grad()
def score_candidates_by_ll(
    stem: str,
    endings: list[str],
    tokenizer,
    model,
    device,
    normalize: str = "bytes",   # "none" | "tokens" | "bytes"（lm-eval 常用 bytes 归一）
):
    """
    返回: best_idx, scores(list[float]) （按 normalize 后的分数）
    """
    assert len(endings) == 4
    enc = tokenizer(stem, return_tensors="pt", add_special_tokens=True).to(device)
    stem_ids = enc.input_ids  # [1, Ls]

    scores = []
    for e in endings:
        e_ids = tokenizer(e, add_special_tokens=False, return_tensors="pt").to(device).input_ids  # [1, Le]
        # 拼接 [stem + ending]
        input_ids = torch.cat([stem_ids, e_ids], dim=1)                        # [1, Ls+Le]
        out = model(input_ids)
        logits = out.logits[:, :-1, :]                                         # 预测下一个 token 的分布
        start = stem_ids.shape[1] - 1                                          # 第一个结尾 token 的预测位置
        cand_logits = logits[:, start : start + e_ids.shape[1], :]             # [1, Le, V]
        log_probs = torch.log_softmax(cand_logits, dim=-1)                     # [1, Le, V]
        tok_lp = log_probs.gather(-1, e_ids.unsqueeze(-1)).squeeze(-1)         # [1, Le]
        s = tok_lp.sum().item()                                                # 未归一的对数似然

        if normalize == "tokens":
            denom = max(1, e_ids.shape[1])
            s = s / denom
        elif normalize == "bytes":
            denom = max(1, len(e.encode("utf-8")))
            s = s / denom
        scores.append(s)

    best_idx = int(torch.tensor(scores).argmax().item())
    return best_idx, scores


def run_hellaswag_eval(
    model,
    tokenizer,
    dataset_file="dataset/hellaswag/test.json",
    device=None,
    batch_size=8,         # 这里只用来控制 tqdm 视觉，不做真 batch（逐条 loglik）
    use_acc_norm=True,    # True→"bytes" 归一（acc_norm），False→不归一（acc）
    limit=None,           # 可设一个上限样本数，用于加速
    quiet=False,
):
    if device is None:
        try:
            device = next(model.parameters()).device
        except:
            device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    with open(dataset_file, "r") as f:
        data = json.load(f)
    if limit is not None:
        data = data[:limit]

    normalize = "bytes" if use_acc_norm else "none"
    total = len(data)
    correct = 0

    bar = tqdm(range(0, total), desc="HellaSwag eval", disable=quiet)
    for i in bar:
        item = data[i]
        instr = item["instruction"]
        label = item["answer"]  # e.g. "ending3"

        stem, endings = parse_mc_from_instruction(instr)
        pred_idx, _ = score_candidates_by_ll(
            stem=stem,
            endings=endings,
            tokenizer=tokenizer,
            model=model,
            device=device,
            normalize=normalize,
        )
        pred_label = f"ending{pred_idx + 1}"
        correct += int(pred_label == label)
        bar.set_postfix(acc=f"{correct/(i+1):.4f}")

    acc = correct / total if total else 0.0
    # 统一返回指标名
    metric_name = "hellaswag/acc_norm" if use_acc_norm else "hellaswag/acc"
    return {metric_name: acc}