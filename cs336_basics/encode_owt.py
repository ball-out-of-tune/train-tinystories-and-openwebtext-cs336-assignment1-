import os
import numpy as np
from transformers import GPT2TokenizerFast
from tqdm import tqdm

# ==========================
# 1. 配置
# ==========================
input_path = "data/owt_train.txt"
output_path = "save/owt_train_tokens.npy"
seq_len = 512
chunk_size = 1000
dtype = np.int32
estimate_lines = 10000  # 用前多少行做 token 数量估算

# ==========================
# 2. 初始化 tokenizer
# ==========================
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

# ==========================
# 3. 估算 token 数量
# ==========================
print(f"用前 {estimate_lines} 行文本估算总 token 数量...")
buffer = []
tokens_estimate = 0
with open(input_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(tqdm(f, total=estimate_lines, desc="估算 token")):
        if i >= estimate_lines:
            break
        line = line.strip()
        if not line:
            continue
        buffer.append(line)
        if len(buffer) >= chunk_size:
            enc = tokenizer(buffer, add_special_tokens=False)["input_ids"]
            tokens_estimate += sum(len(x) for x in enc)
            buffer = []
    if buffer:
        enc = tokenizer(buffer, add_special_tokens=False)["input_ids"]
        tokens_estimate += sum(len(x) for x in enc)

print(f"前 {estimate_lines} 行 token 数量: {tokens_estimate}")
# 可以根据实际文本总行数估算 total_tokens，比如假设总行数 total_lines
total_lines = sum(1 for _ in open(input_path, "r", encoding="utf-8"))
total_tokens = int(tokens_estimate / estimate_lines * total_lines)
print(f"预估总 token 数量: {total_tokens}")

# ==========================
# 4. 创建 memmap 文件
# ==========================
os.makedirs(os.path.dirname(output_path), exist_ok=True)
fp = np.memmap(output_path, dtype=dtype, mode="w+", shape=((int)(total_tokens * 1.05),))

# ==========================
# 5. 逐段编码并写入 memmap
# ==========================
print("开始逐段编码写入 memmap...")
pos = 0
with open(input_path, "r", encoding="utf-8") as f:
    buffer = []
    pbar = tqdm(total=total_lines, desc="写入 memmap")
    for line in f:
        line = line.strip()
        if not line:
            pbar.update(1)
            continue
        buffer.append(line)
        if len(buffer) >= chunk_size:
            enc = tokenizer(buffer, add_special_tokens=False)["input_ids"]
            for tokens in enc:
                fp[pos:pos+len(tokens)] = np.array(tokens, dtype=dtype)
                pos += len(tokens)
            buffer = []
        pbar.update(len(buffer))
    if buffer:
        enc = tokenizer(buffer, add_special_tokens=False)["input_ids"]
        for tokens in enc:
            fp[pos:pos+len(tokens)] = np.array(tokens, dtype=dtype)
            pos += len(tokens)
        pbar.update(len(buffer))
    pbar.close()

# ==========================
# 6. 刷新磁盘
# ==========================
fp.flush()
print(f"写入完成: {output_path}, 总 token 数量: {pos}")
