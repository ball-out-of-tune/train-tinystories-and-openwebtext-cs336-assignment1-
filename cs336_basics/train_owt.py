import datetime
import torch
import wandb
from pretrained_config import PretrainedConfig
from datetime import datetime
import os

def train_model(config : PretrainedConfig):
    scaler = torch.GradScaler()
    # setup logger
    run = wandb.init(
        project=config.project_name,
        name=datetime.now().strftime("%Y%m%d_%H%M%S"),
        config=config.__dict__
    )
    print("wandb.init OK")
    
    # 创建checkpoint文件夹
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    device = torch.device(config.device)

    #设置PyTorch中乘法精度
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_float32_matmul_precision("medium")


import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import GPT2TokenizerFast

# ===== 配置 =====
device = "cuda" if torch.cuda.is_available() else "cpu"
context_length = 512
batch_size = 8

# ===== 1. 加载数据 =====
dataset = load_dataset("openwebtext", split="train[:1%]")  # 可先用1%子集测试

# 查看前几个样本
for i in range(3):
    print(f"样本 {i}:")
    print(dataset[i])
    print("-" * 50)


    
