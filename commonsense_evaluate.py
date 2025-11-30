import copy
import json
import os
import re
import sys
import argparse

import torch

sys.path.append(os.path.join(os.getcwd(), "peft/src/"))

from tqdm import tqdm
from transformers import GenerationConfig, LlamaForCausalLM, LlamaTokenizer, AutoModelForCausalLM, AutoTokenizer
from transformers import AutoConfig
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  # noqa: E722
    pass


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
        temperature=0.1,
        top_p=0.75,
        top_k=40,
        num_beams=4,
        max_new_tokens=128,
        **kwargs,
    ):
        prompts = [generate_prompt(instruction, input) for instruction in instructions]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        
        # ⭐ 保存输入长度
        input_length = input_ids.shape[1]
        
        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            do_sample=True,
            **kwargs,
        )
        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=max_new_tokens,
            )
        
        # ⭐ 只取新生成的部分
        generated_sequences = generation_output.sequences
        new_tokens = generated_sequences[:, input_length:]  # 只取新生成的tokens
        
        # ⭐ 只解码新生成的部分
        outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        
        # 移除原来的处理逻辑，因为不再需要
        outputs = [o.strip() for o in outputs]

        print("=============================")
        print("模型生成的批量回答列表")
        print(outputs)
        return outputs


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

        outputs = evaluate(instructions)

        for data, output in zip(batch, outputs):
            label = data.get('answer')
            flag = False
            predict = extract_answer(args, output)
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


# def generate_prompt(instruction, input=None):
#     if input:
#         return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

#                 ### Instruction:
#                 {instruction}

#                 ### Input:
#                 {input}

#                 ### Response:
#                 """  # noqa: E501
#     else:
#         return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request. 

#                 ### Instruction:
#                 {instruction}

#                 ### Response:
#                 """  # noqa: E501


# def generate_prompt(instruction, input=None):
#     if input:
#         return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

#                 ### Instruction:
#                 {instruction}

#                 ### Input:
#                 {input}

#                 ### Response:
#                 """  # noqa: E501
#     else:
#         return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request. 

#                 ### Instruction:
#                 {instruction}

#                 ### Response:
#                 """  # noqa: E501


def generate_prompt(instruction, input=None):
    if input:
        return f"{instruction}\n\n{input}\n\nAnswer:"
    else:
        return f"{instruction}\n\nAnswer:"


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


# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataset', choices=["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Challenge", "ARC-Easy", "openbookqa"],
#                         required=True)
#     parser.add_argument('--model', choices=['LLaMA-7B', "LLaMA-13B",'BLOOM-7B', 'GPT-j-6B'], required=True)
#     parser.add_argument('--adapter', choices=['LoRA', 'AdapterP', 'AdapterH', 'Parallel'],
#                         required=True)
#     parser.add_argument('--base_model', required=True)
#     parser.add_argument('--lora_weights', required=True)
#     parser.add_argument('--batch_size', type=int, required=True)
#     parser.add_argument('--load_8bit', action='store_true', default=False)

#     return parser.parse_args()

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
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            load_in_8bit=load_8bit,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        ) # fix zwq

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


# def extract_answer(args, sentence: str) -> float:
#     dataset = args.dataset
#     if dataset == 'boolq':
#         sentence_ = sentence.strip()
#         pred_answers = re.findall(r'true|false', sentence_)
#         if not pred_answers:
#             return ""
#         return pred_answers[0]
#     elif dataset == 'piqa':
#         sentence_ = sentence.strip()
#         pred_answers = re.findall(r'solution1|solution2', sentence_)
#         if not pred_answers:
#             return ""
#         return pred_answers[0]
#     elif dataset in ['social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa']:
#         sentence_ = sentence.strip()
#         pred_answers = re.findall(r'answer1|answer2|answer3|answer4|answer5', sentence_)
#         if not pred_answers:
#             return ""
#         return pred_answers[0]
#     elif dataset == 'hellaswag':
#         sentence_ = sentence.strip()
#         pred_answers = re.findall(r'ending1|ending2|ending3|ending4', sentence_)
#         if not pred_answers:
#             return ""
#         return pred_answers[0]
#     elif dataset == 'winogrande':
#         sentence_ = sentence.strip()
#         pred_answers = re.findall(r'option1|option2', sentence_)
#         if not pred_answers:
#             return ""
#         return pred_answers[0]

def extract_answer(args, sentence: str) -> str:  # 注意返回类型应该是str不是float
    dataset = args.dataset
    if dataset == 'boolq':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'true|false', sentence_, re.IGNORECASE)  # 添加忽略大小写
        if not pred_answers:
            return ""
        return pred_answers[0].lower()  # 统一转为小写
    elif dataset == 'piqa':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'solution1|solution2', sentence_, re.IGNORECASE)
        if not pred_answers:
            return ""
        return pred_answers[0].lower()
    elif dataset in ['social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa']:
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'answer1|answer2|answer3|answer4|answer5', sentence_, re.IGNORECASE)
        if not pred_answers:
            return ""
        return pred_answers[0].lower()
    elif dataset == 'hellaswag':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'ending1|ending2|ending3|ending4', sentence_, re.IGNORECASE)
        if not pred_answers:
            return ""
        return pred_answers[0].lower()
    elif dataset == 'winogrande':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'option1|option2', sentence_, re.IGNORECASE)
        if not pred_answers:
            return ""
        return pred_answers[0].lower()


if __name__ == "__main__":
    main()
