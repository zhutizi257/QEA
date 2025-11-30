import logging
import os
from datetime import datetime
import sys
from pathlib import Path


class ExperimentLogger:
    def __init__(self, base_log_dir="./experiment_logs", experiment_name="quantum_training", filename_without_ext=""):
        self.base_log_dir = Path(base_log_dir)
        self.experiment_name = experiment_name

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = self.base_log_dir / f"{experiment_name}_{self.timestamp}_{filename_without_ext}"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_dir / "training.log"
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.config_file = self.log_dir / "config.json"

        self._setup_logger()


    def _setup_logger(self):

        self.logger = logging.getLogger(f"experiment_{self.timestamp}")
        self.logger.setLevel(logging.INFO)

        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)

        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%m-%d %H:%M'
        )

        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        self.logger.info("=" * 80)
        self.logger.info(f" 实验开始: {self.experiment_name}")
        self.logger.info(f" 日志目录: {self.log_dir}")
        self.logger.info(f" 开始时间: {datetime.now().strftime('%m-%d %H:%M')}")
        self.logger.info("=" * 80)

    def info(self, message):
        self.logger.info(message)

    def warning(self, message):
        self.logger.warning(message)

    def error(self, message):
        self.logger.error(message)

    def log_metrics(self, step, metrics_dict):
        import json

        metrics_entry = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            **metrics_dict
        }

        with open(self.metrics_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(metrics_entry, ensure_ascii=False) + '\n')

        metrics_str = ", ".join([f"{k}: {v}" for k, v in metrics_dict.items()])
        self.logger.info(f"📊 Step {step} Metrics - {metrics_str}")

    def save_config(self, args):
        import json

        config_dict = {}

        if hasattr(args, '__dataclass_fields__'):
            config_dict = {
                field: getattr(args, field)
                for field in args.__dataclass_fields__.keys()
            }
        else:
            config_dict = {
                key: value for key, value in vars(args).items()
                if not key.startswith('_') and not callable(value)
            }

        def make_serializable(obj):
            if isinstance(obj, (list, tuple)):
                return list(obj)
            elif hasattr(obj, '__dict__'):
                return str(obj)
            else:
                return obj

        serializable_config = {
            key: make_serializable(value)
            for key, value in config_dict.items()
        }

        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_config, f, indent=2, ensure_ascii=False)

        self.logger.info(f"配置已保存到: {self.config_file}")

    def log_model_info(self, model):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.logger.info("    模型信息:")
        self.logger.info(f"   总参数量: {total_params:,}")
        self.logger.info(f"   可训练参数: {trainable_params:,}")
        self.logger.info(f"   可训练比例: {trainable_params / total_params * 100:.2f}%")

        self.logger.info(" 参数分布:")
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.logger.info(f"    {name}: {param.numel():,}")
            else:
                self.logger.info(f"    {name}: {param.numel():,}")

    def finalize(self, results=None):
        self.logger.info("=" * 80)
        self.logger.info("实验完成!")
        self.logger.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if results:
            self.logger.info("📊 最终结果:")
            for key, value in results.items():
                self.logger.info(f"   {key}: {value}")

            results_file = self.log_dir / "final_results.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                import json
                json.dump(results, f, indent=2, ensure_ascii=False)

            self.logger.info(f"结果已保存到: {results_file}")

        self.logger.info("=" * 80)
