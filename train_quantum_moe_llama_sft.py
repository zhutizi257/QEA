# -*- coding: utf-8 -*-
"""
在 LLaMA-8B 上，将每一层的 MLP(FFN) 替换为 Quantum-MoE FFN，然后做指令微调（不使用 LoRA）
依赖：transformers>=4.43, datasets, trl, accelerate, pennylane
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List

# 量子计算相关导入
try:
    import pennylane as qml
    HAS_QUANTUM = True
    print("✅ PennyLane 可用")
except ImportError:
    print("⚠️ 未安装 pennylane，将使用经典近似")
    HAS_QUANTUM = False

from datasets import load_dataset, concatenate_datasets, DatasetDict
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, TrainingArguments,
    LlamaTokenizer, LlamaTokenizerFast
)

# 修复 SFTTrainer 导入
try:
    from trl import SFTTrainer
    HAS_TRL = True
except ImportError:
    print("⚠️ 未安装 trl，尝试使用 Trainer")
    from transformers import Trainer as SFTTrainer
    HAS_TRL = False

# ====== 可调参数 ======
BASE_MODEL = "/home/zhangchenhao/project/pretrained_model/Llama-7b"
OUTPUT_DIR = "/home/zhangchenhao/project/dfq_fine_tuning/logs2/llama/quantum_moe_sft"
BF16 = True
SEQLEN = 4096
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 16
EPOCHS = 1
LR = 2e-4
WARMUP_RATIO = 0.03

# 量子与路由设置
N_QUBITS_FFN = 8
ROUTER_TEMP_START = 1.0
ROUTER_TEMP_END = 0.4
ROUTER_ANNEAL_STEPS = 3000
ROUTER_INIT_BIAS = 1.5
TOTAL_TRAINING_STEPS_HINT = 200000
QUANTUM_FORCE_STEPS = 2000

# 只替换最后 N 层的 FFN 为 Quantum-MoE
LAST_N_MOE_LAYERS = 8

# 训练参数策略
TRAIN_QUANTUM_ONLY = True

def check_trl_version():
    """检查TRL版本和SFTTrainer的可用性"""
    try:
        import trl
        print(f"📦 TRL 版本: {trl.__version__}")
        
        # 检查SFTTrainer的签名
        import inspect
        sig = inspect.signature(SFTTrainer.__init__)
        params = list(sig.parameters.keys())
        print(f"🔍 SFTTrainer 参数: {params}")
        
        return True
    except Exception as e:
        print(f"⚠️ TRL 检查失败: {e}")
        return False

def check_model_path(model_path):
    """检查模型路径和必要文件"""
    print(f"🔍 检查模型路径: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ 路径不存在: {model_path}")
        return False
    
    if not os.path.isdir(model_path):
        print(f"❌ 不是目录: {model_path}")
        return False
    
    # 检查必要的文件
    required_files = [
        'config.json',
        'pytorch_model.bin',  # 或 model.safetensors
    ]
    
    tokenizer_files = [
        'tokenizer.json',
        'tokenizer_config.json',
        'vocab.json',
        'merges.txt',
        'special_tokens_map.json'
    ]
    
    print("📋 检查模型文件:")
    all_files = os.listdir(model_path)
    
    for file in required_files:
        if file in all_files:
            print(f"  ✅ {file}")
        elif 'pytorch_model.bin' == file and any(f.endswith('.safetensors') for f in all_files):
            print(f"  ✅ 找到 .safetensors 文件（替代 {file}）")
        else:
            print(f"  ❌ 缺少 {file}")
    
    print("📋 检查分词器文件:")
    tokenizer_found = 0
    for file in tokenizer_files:
        if file in all_files:
            print(f"  ✅ {file}")
            tokenizer_found += 1
        else:
            print(f"  ❌ 缺少 {file}")
    
    if tokenizer_found == 0:
        print("⚠️ 未找到任何分词器文件，这可能导致分词器加载失败")
        return False
    
    print(f"📂 目录内容预览: {all_files[:10]}...")
    return True

def load_tokenizer_with_fallback(model_path):
    """尝试多种方式加载分词器"""
    print(f"📝 尝试加载分词器: {model_path}")
    
    # 方法1: AutoTokenizer
    try:
        print("  🔄 尝试 AutoTokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,  # 先尝试慢速版本
            trust_remote_code=True,
            legacy=False
        )
        if tokenizer and hasattr(tokenizer, 'pad_token'):
            print("  ✅ AutoTokenizer 加载成功")
            return tokenizer
    except Exception as e:
        print(f"  ❌ AutoTokenizer 失败: {e}")
    
    # 方法2: LlamaTokenizer
    try:
        print("  🔄 尝试 LlamaTokenizer...")
        tokenizer = LlamaTokenizer.from_pretrained(
            model_path,
            legacy=False
        )
        if tokenizer and hasattr(tokenizer, 'pad_token'):
            print("  ✅ LlamaTokenizer 加载成功")
            return tokenizer
    except Exception as e:
        print(f"  ❌ LlamaTokenizer 失败: {e}")
    
    # 方法3: LlamaTokenizerFast
    try:
        print("  🔄 尝试 LlamaTokenizerFast...")
        tokenizer = LlamaTokenizerFast.from_pretrained(
            model_path,
            legacy=False
        )
        if tokenizer and hasattr(tokenizer, 'pad_token'):
            print("  ✅ LlamaTokenizerFast 加载成功")
            return tokenizer
    except Exception as e:
        print(f"  ❌ LlamaTokenizerFast 失败: {e}")
    
    # 方法4: 使用官方LLaMA模型名称作为后备
    fallback_models = [
        "meta-llama/Llama-2-7b-hf",
        "huggyllama/llama-7b",
        "decapoda-research/llama-7b-hf"
    ]
    
    for fallback in fallback_models:
        try:
            print(f"  🔄 尝试后备模型: {fallback}")
            tokenizer = AutoTokenizer.from_pretrained(
                fallback,
                use_fast=False,
                trust_remote_code=True
            )
            if tokenizer and hasattr(tokenizer, 'pad_token'):
                print(f"  ✅ 后备模型 {fallback} 加载成功")
                print("  ⚠️ 注意：使用的是后备分词器，请确保与你的模型兼容")
                return tokenizer
        except Exception as e:
            print(f"  ❌ 后备模型 {fallback} 失败: {e}")
    
    print("  ❌ 所有分词器加载方法都失败了")
    return None

def check_dependencies():
    """检查必要依赖"""
    required_packages = ['torch', 'transformers', 'datasets', 'trl']
    missing = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ 缺少依赖: {missing}")
        print(f"请安装: pip install {' '.join(missing)}")
        return False
    
    # 检查transformers版本
    import transformers
    print(f"📦 transformers 版本: {transformers.__version__}")
    
    # 检查TRL版本
    check_trl_version()
    
    return True

class SoftToHardRouter(nn.Module):
    def __init__(self, d_model, total_training_steps=200000,
                 quantum_force_steps: int = 2000,
                 temp_start: float = 2.0,
                 temp_end: float = 0.7,
                 anneal_steps: int = 3000,
                 init_bias: float = 1.0):
        super().__init__()
        self.gate = nn.Linear(d_model, 2)

        # 初始偏置改为偏向量子
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([-init_bias, init_bias]))

        self.register_buffer('training_step', torch.tensor(0))
        self.total_training_steps = total_training_steps
        self.quantum_force_steps = quantum_force_steps
        self.temp_start = temp_start
        self.temp_end = temp_end
        self.anneal_steps = max(1, anneal_steps)

    def _current_temperature(self):
        """线性退火温度"""
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        
        if step < self.quantum_force_steps:
            return 0.1  # 低温度，更确定性
        
        free_step = step - self.quantum_force_steps
        t = min(1.0, free_step / self.anneal_steps)
        return self.temp_start + t * (self.temp_end - self.temp_start)

    def update_step(self):
        if isinstance(self.training_step, torch.Tensor):
            self.training_step += 1
        else:
            self.training_step = torch.tensor(self.training_step + 1)

    def get_routing_status(self):
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        temperature = self._current_temperature()
        
        if step < self.quantum_force_steps:
            return {
                'step': step,
                'phase': 'force_quantum',
                'stage_info': f"强制量子阶段 ({step}/{self.quantum_force_steps})",
                'temperature': temperature,
                'progress': step / self.quantum_force_steps,
                'use_soft_routing': True
            }
        else:
            free_step = step - self.quantum_force_steps
            return {
                'step': step,
                'phase': 'free_competition',
                'stage_info': f"自由竞争阶段 (T={temperature:.3f})",
                'temperature': temperature,
                'progress': min(1.0, free_step / max(1, self.total_training_steps - self.quantum_force_steps)),
                'use_soft_routing': True
            }

    def calculate_enhanced_routing_loss(self, routing_weights, logits):
        """轻度熵正则 + 负载均衡"""
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        
        if step < self.quantum_force_steps:
            loss_weight = 0.001
        else:
            loss_weight = 0.005
            
        losses = []
        
        # 负载均衡
        expert_usage = routing_weights.mean(dim=[0, 1])  # [2]
        balance_loss = torch.var(expert_usage)
        losses.append(balance_loss * loss_weight)
        
        # 熵正则
        routing_probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(routing_probs * torch.log(routing_probs + 1e-8), dim=-1).mean()
        losses.append(entropy * (loss_weight * 0.1))
        
        return sum(losses)

    def forward(self, x, force_evaluation_mode=False):
        logits = self.gate(x)  # [B,S,2]
        step = int(self.training_step.item()) if isinstance(self.training_step, torch.Tensor) else int(self.training_step)
        
        # 量子强制期给量子专家额外偏置
        if step < self.quantum_force_steps and not force_evaluation_mode:
            quantum_boost = torch.tensor([0.0, 5.0], device=logits.device, dtype=logits.dtype)
            logits = logits + quantum_boost.unsqueeze(0).unsqueeze(0)
        
        temperature = self._current_temperature()
        routing_weights = F.softmax(logits / temperature, dim=-1)

        routing_loss = self.calculate_enhanced_routing_loss(routing_weights, logits)
        
        phase = 'force_quantum' if step < self.quantum_force_steps else 'free_competition'
        return routing_weights, routing_loss, phase, temperature


def create_qnode(q_device, n_qubits, n_layers=3):
    """创建量子节点"""
    if not HAS_QUANTUM:
        raise ImportError("需要安装 pennylane: pip install pennylane pennylane-lightning")
    
    dev = qml.device(q_device, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qffn_qnode(inputs, weights):
        # 确保输入是实数
        if torch.is_complex(inputs):
            inputs = inputs.real
        if torch.is_complex(weights):
            weights = weights.real

        # 角度编码
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))

        # 变分层
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[layer, i, 0], wires=i)
                qml.RY(weights[layer, i, 1], wires=i)
                qml.RZ(weights[layer, i, 2], wires=i)

            # 纠缠层
            if layer % 2 == 0:
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
            else:
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])

                # 额外的参数化门
                for i in range(min(3, n_qubits - 1)):
                    if weights.shape[2] > 3:  # 确保有足够的参数
                        qml.CRZ(weights[layer, i, 3], wires=[i, i + 1])

        # 测量
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qffn_qnode


class QuantumFFN(nn.Module):
    def __init__(self, d_model, n_qubits, q_device, n_layers=3, dropout_p: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # 输入投影
        self.proj_in = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.GELU(),
            nn.Linear(16, n_qubits),
            nn.LayerNorm(n_qubits)
        )

        # 输出投影
        self.proj_out = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(16, d_model)
        )

        # 缩放参数
        self.scale = nn.Parameter(torch.tensor(1e-2))

        # 量子层或经典近似
        if HAS_QUANTUM:
            qnode = create_qnode(q_device, n_qubits, n_layers)
            weight_shapes = {"weights": (n_layers, n_qubits, 6)}
            self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
        else:
            # 经典近似
            self.quantum_layer = nn.Sequential(
                nn.Linear(n_qubits, n_qubits * 2),
                nn.Tanh(),
                nn.Linear(n_qubits * 2, n_qubits),
                nn.Tanh()
            )
            
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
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

        # 量子处理
        q_out = self.quantum_layer(flat)
        if torch.is_complex(q_out):
            q_out = q_out.real

        # 输出投影
        out = self.proj_out(q_out)                         # [B*S, H]
        out = self.scale * out
        return out.view(*orig_shape, self.d_model)


class QuantumMoEFFN(nn.Module):
    def __init__(self, original_ffn_components, d_model, n_qubits=8, q_device="default.qubit",
                 total_training_steps=200000,
                 quantum_force_steps: int = 2000,
                 temp_start: float = 1.0, temp_end: float = 0.4, 
                 anneal_steps: int = 3000, init_bias: float = 1.5):
        super().__init__()
        self.d_model = d_model
        
        # 处理经典专家组件
        self.classical_activation = None
        original_ffn_components_copy = dict(original_ffn_components)
        
        # 提取激活函数
        if 'activation_fn' in original_ffn_components_copy:
            self.classical_activation = original_ffn_components_copy.pop('activation_fn')
        if 'act_fn' in original_ffn_components_copy:
            self.classical_activation = original_ffn_components_copy.pop('act_fn')
            
        self.classical_expert = nn.ModuleDict(original_ffn_components_copy)

        # 量子专家
        self.quantum_expert = QuantumFFN(
            d_model=d_model,
            n_qubits=n_qubits,
            q_device=q_device,
            n_layers=3,
            dropout_p=0.1
        )

        # 路由器
        self.router = SoftToHardRouter(
            d_model, total_training_steps,
            quantum_force_steps=quantum_force_steps,
            temp_start=temp_start, temp_end=temp_end,
            anneal_steps=anneal_steps, init_bias=init_bias
        )

        # 缩放参数
        self.classical_scale = nn.Parameter(torch.ones(1))
        self.quantum_scale = nn.Parameter(torch.ones(1))
        
        # 状态跟踪
        self.last_routing_loss = torch.tensor(0.0)
        self.register_buffer('classical_usage_count', torch.tensor(0))
        self.register_buffer('quantum_usage_count', torch.tensor(0))

    def _forward_classical_expert(self, x):
        """前向传播经典专家"""
        if 'fc1' in self.classical_expert and 'fc2' in self.classical_expert:
            # 标准FFN结构
            hidden = self.classical_expert['fc1'](x)
            act = self.classical_activation or F.gelu
            hidden = act(hidden) if not isinstance(act, nn.Module) else act(hidden)
            output = self.classical_expert['fc2'](hidden)
            
        elif 'gate_proj' in self.classical_expert:
            # LLaMA SwiGLU结构
            gate = self.classical_expert['gate_proj'](x)
            up = self.classical_expert['up_proj'](x)
            
            # 应用激活函数到gate
            act = self.classical_activation or F.silu
            gate = act(gate) if not isinstance(act, nn.Module) else act(gate)
            
            # SwiGLU: gate * up
            hidden = gate * up
            output = self.classical_expert['down_proj'](hidden)
            
        else:
            raise ValueError(f"不支持的FFN结构: {list(self.classical_expert.keys())}")
            
        return output

    def forward(self, x, force_evaluation_mode=False):
        # 路由决策
        routing_weights, routing_loss, phase, temperature = self.router(x, force_evaluation_mode)
        self.last_routing_loss = routing_loss

        # 经典专家前向传播
        try:
            classical_output = self._forward_classical_expert(x) * self.classical_scale
        except Exception as e:
            print(f"经典专家错误: {e}")
            classical_output = torch.zeros_like(x)

        # 量子专家前向传播
        try:
            quantum_output = self.quantum_expert(x) * self.quantum_scale
        except Exception as e:
            print(f"量子专家错误: {e}")
            quantum_output = torch.zeros_like(x)

        # 加权组合
        classical_weight = routing_weights[:, :, 0:1]
        quantum_weight = routing_weights[:, :, 1:2]
        combined_output = classical_output * classical_weight + quantum_output * quantum_weight

        # 使用统计
        self.classical_usage_count += classical_weight.sum().long()
        self.quantum_usage_count += quantum_weight.sum().long()

        return combined_output, routing_loss, phase, temperature

    def get_expert_usage_stats(self):
        """获取专家使用统计"""
        classical_count = int(self.classical_usage_count.item()) if isinstance(self.classical_usage_count, torch.Tensor) else int(self.classical_usage_count)
        quantum_count = int(self.quantum_usage_count.item()) if isinstance(self.quantum_usage_count, torch.Tensor) else int(self.quantum_usage_count)

        total_usage = classical_count + quantum_count
        if total_usage > 0:
            classical_ratio = classical_count / total_usage
            quantum_ratio = quantum_count / total_usage
        else:
            classical_ratio = quantum_ratio = 0.5
            
        return {
            'classical_usage': classical_count,
            'quantum_usage': quantum_count,
            'classical_ratio': classical_ratio,
            'quantum_ratio': quantum_ratio
        }
    
    def get_routing_loss(self):
        """获取路由损失"""
        return self.last_routing_loss


class LlamaHybridMLP(nn.Module):
    """
    替换 LLaMA 的 MLP 为 Quantum-MoE FFN
    """
    def __init__(self, original_mlp: nn.Module, hidden_size: int):
        super().__init__()
        
        # 提取原MLP组件
        original_ffn_components = {}
        for attr in ["gate_proj", "up_proj", "down_proj", "act_fn"]:
            if hasattr(original_mlp, attr):
                original_ffn_components[attr] = getattr(original_mlp, attr)
                
        # 兜底方案
        if not original_ffn_components:
            original_ffn_components = {
                "fc1": nn.Linear(hidden_size, hidden_size * 4),
                "fc2": nn.Linear(hidden_size * 4, hidden_size),
                "activation_fn": nn.SiLU()
            }

        # 构建 Quantum-MoE FFN
        self.ffn = QuantumMoEFFN(
            original_ffn_components=original_ffn_components,
            d_model=hidden_size,
            n_qubits=N_QUBITS_FFN,
            q_device="default.qubit",
            total_training_steps=TOTAL_TRAINING_STEPS_HINT,
            quantum_force_steps=QUANTUM_FORCE_STEPS,
            temp_start=ROUTER_TEMP_START,
            temp_end=ROUTER_TEMP_END,
            anneal_steps=ROUTER_ANNEAL_STEPS,
            init_bias=ROUTER_INIT_BIAS
        )

        self.hidden_size = hidden_size

    def forward(self, x):
        out, routing_loss, _, _ = self.ffn(x)
        self.last_routing_loss = routing_loss
        return out

def _format_messages_to_text(messages, tokenizer=None):
    """
    输入: messages=[{'role':'user'/'assistant'/'system', 'content': str}, ...]
    输出: 单一字符串，用于 SFTTrainer 的 dataset_text_field='text'
    """
    # 过滤空 content 的消息
    msgs = [m for m in messages if isinstance(m.get("content", None), str) and len(m["content"].strip()) > 0]

    if len(msgs) == 0:
        return ""

    # 优先使用 tokenizer 的 chat 模板（若模型/分词器支持）
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,                # 返回字符串而不是 ids
                add_generation_prompt=False    # 包含 assistant 的回答一起训练
            )
        except Exception:
            pass

    # Fallback：朴素文本模板（不依赖 chat template）
    buf = []
    for m in msgs:
        role = m.get("role", "user").strip().lower()
        role = "system" if role == "system" else ("assistant" if role == "assistant" else "user")
        buf.append(f"<|{role}|>: {m['content'].strip()}")
    return "\n".join(buf)


def replace_llama_mlp_with_quantum_moe(model, last_n_layers: int = LAST_N_MOE_LAYERS) -> List[int]:
    """
    将 LLaMA 的最后 N 层 MLP 替换为 Quantum-MoE
    """
    assert hasattr(model, "model") and hasattr(model.model, "layers"), "不是有效的LLaMA模型结构"
    
    layers = model.model.layers
    hidden = model.config.hidden_size

    total = len(layers)
    
    n = total
    target_idx = list(range(0, total))

    print(f"🔄 开始替换所有 {n} 层 MLP...")
    
    for i in target_idx:
        orig_mlp = layers[i].mlp
        new_mlp = LlamaHybridMLP(orig_mlp, hidden)
        
        # 确保设备一致
        device = next(model.parameters()).device
        new_mlp = new_mlp.to(device)
        
        layers[i].mlp = new_mlp
        print(f"  ✅ 层 {i} MLP 已替换")

    print(f"✅ 替换完成：层索引 {target_idx}")
    return target_idx


def freeze_for_quantum_only_training(model):
    """
    冻结策略：只训练量子相关参数
    """
    trainable_keywords = [
        "ffn.quantum_expert",
        "ffn.router",
        "ffn.quantum_scale",
        "ffn.classical_scale",
        "norm", "Norm",
        "lm_head"
    ]
    
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        
        if any(keyword in name for keyword in trainable_keywords):
            param.requires_grad = True
            trainable_params += param.numel()
        else:
            param.requires_grad = False
            frozen_params += param.numel()

    print("🔒 参数冻结策略：仅训练量子/路由相关参数")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练: {trainable_params:,} ({trainable_params/total_params:.2%})")
    print(f"  已冻结: {frozen_params:,} ({frozen_params/total_params:.2%})")

from datasets import load_dataset, DatasetDict

def build_sft_dataset(tokenizer, split="train", cache_dir=None, take_ratio=1.0) -> DatasetDict:
    """
    直接加载 allenai/tulu-v2-sft-mixture，用作 SFT 训练数据。
    """
    print("📊 正在加载: allenai/tulu-v2-sft-mixture")
    raw = load_dataset(
        "/home/zhangchenhao/project/dataset/allenai___tulu-v2-sft-mixture",
        split=split,
        cache_dir=cache_dir
    )

    print("🧹 过滤空消息（有些样本含空轮次，官方建议自行过滤）")
    def _drop_empty_msgs(example):
        msgs = example.get("messages", [])
        # 保留有字符串且非空的消息
        msgs = [m for m in msgs if isinstance(m.get("content", None), str) and len(m["content"].strip()) > 0]
        example["messages"] = msgs
        return example

    raw = raw.map(_drop_empty_msgs)

    def _keep_nonempty(example):
        return len(example.get("messages", [])) >= 2  # 至少保留一个 user/assistant 轮次
    raw = raw.filter(_keep_nonempty)

    # 将 messages -> text
    print("🧩 格式化 messages 为 text")
    def _to_text(example):
        text = _format_messages_to_text(example["messages"], tokenizer=tokenizer)
        return {"text": text}

    proc = raw.map(_to_text, remove_columns=[c for c in raw.column_names if c != "text"])

    # 可选：子采样
    if 0 < take_ratio < 1.0:
        n_take = int(len(proc) * take_ratio)
        proc = proc.select(range(n_take))
        print(f"⚠️ 子采样 take_ratio={take_ratio} -> 取 {n_take} 条样本用于快速调试")

    print(f"✅ TULU-V2 数据准备完成: {len(proc):,} 样本；字段: {proc.column_names}")
    return DatasetDict({"train": proc})

def create_sft_trainer(model, tokenizer, training_args, train_dataset):
    """创建SFT训练器（TRL）——可以直接吃 'text' 字段"""
    print("🎯 创建SFT训练器...")

    # ### CHANGED: 直接使用 TRL 的 SFTTrainer，并显式传入 dataset_text_field / max_seq_length / packing
    from trl import SFTTrainer, SFTConfig  # ### CHANGED

    sft_cfg = SFTConfig(  # ### NEW
        dataset_text_field="text",      # 告诉 SFTTrainer 用哪个字段拿原始文本
        max_seq_length=SEQLEN,          # 你的全局常量
        packing=True,                   # 打包样本提升吞吐
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,            # ### CHANGED: 让 TRL 负责 tokenize
        args=training_args,
        train_dataset=train_dataset,
        **sft_cfg.__dict__,             # ### NEW: 兼容不同 TRL 版本的写法
    )
    print("✅ 使用 TRL.SFTTrainer（dataset_text_field='text'）")
    return trainer


def main():
    print("🚀 开始 Quantum-MoE LLaMA 微调训练")
    print(f"基座模型: {BASE_MODEL}")
    print(f"输出目录: {OUTPUT_DIR}")
    
    # 检查依赖
    if not check_dependencies():
        return

    # 检查模型路径和文件
    if not check_model_path(BASE_MODEL):
        print("\n💡 解决方案:")
        print("1. 确认模型路径是否正确")
        print("2. 确认模型目录包含必要的分词器文件")
        print("3. 尝试重新下载模型")
        print("4. 或使用 Hugging Face 模型名称，如: 'meta-llama/Llama-2-7b-hf'")
        return

    try:
        # 1. 加载分词器
        print(f"\n📝 加载分词器...")
        tokenizer = load_tokenizer_with_fallback(BASE_MODEL)
        
        if tokenizer is None:
            print("❌ 所有分词器加载方法都失败了")
            return
        
        # 设置pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        print(f"✅ 分词器加载成功，词汇量: {len(tokenizer):,}")

        # 2. 加载模型
        print("\n🤖 加载基座模型...")
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.bfloat16 if BF16 else torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        print(f"✅ 模型加载成功，参数量: {model.num_parameters():,}")

        # 3. 替换MLP为Quantum-MoE
        print(f"\n🔄 替换层为 Quantum-MoE...")
        replaced_layers = replace_llama_mlp_with_quantum_moe(model, LAST_N_MOE_LAYERS)

        # 4. 参数冻结策略
        if TRAIN_QUANTUM_ONLY:
            print("\n🔒 应用参数冻结策略...")
            freeze_for_quantum_only_training(model)
        else:
            print("\n🔓 全参数训练模式")

        # 5. 构建数据集
        print("\n📊 构建训练数据集（TÜLU-V2 SFT Mixture）...")
        dataset = build_sft_dataset(
            tokenizer=tokenizer,
            split="train",
            cache_dir="/home/zhangchenhao/project/dataset/allenai___tulu-v2-sft-mixture",
            take_ratio=1.0
        )

        # 6. 训练配置
        print("\n⚙️ 配置训练参数...")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=PER_DEVICE_BATCH,
            gradient_accumulation_steps=GRAD_ACCUM,
            num_train_epochs=EPOCHS,
            learning_rate=LR,
            logging_steps=20,
            save_steps=1000,
            bf16=BF16,
            gradient_checkpointing=True,
            lr_scheduler_type="cosine",
            warmup_ratio=WARMUP_RATIO,
            optim="adamw_torch",
            report_to=None,
            save_safetensors=True,
            dataloader_drop_last=True,
            remove_unused_columns=False
        )

        # 7. 创建训练器 - 使用新的兼容函数
        trainer = create_sft_trainer(
            model=model,
            tokenizer=tokenizer,
            training_args=training_args,
            train_dataset=dataset["train"]
        )

        # 8. 开始训练
        print("\n🚀 开始训练...")
        print(f"训练配置:")
        print(f"  - 批次大小: {PER_DEVICE_BATCH}")
        print(f"  - 梯度累积: {GRAD_ACCUM}")
        print(f"  - 学习率: {LR}")
        print(f"  - 训练轮数: {EPOCHS}")
        print(f"  - 序列长度: {SEQLEN}")
        
        trainer.train()

        # 9. 保存模型
        print("\n💾 保存训练结果...")
        trainer.model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        
        print(f"✅ 训练完成！模型已保存到: {OUTPUT_DIR}")
        print("\n🎉 Quantum-MoE LLaMA 微调训练成功完成！")

    except Exception as e:
        print(f"\n❌ 训练过程发生错误: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
