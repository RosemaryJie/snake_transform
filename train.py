from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tokenizer import frames_to_tokens, action_to_token_id, N_FRAMES, ID_TO_TOKEN, VOCAB_SIZE
from model import SnakeGPT

DATA_DIR = "data_aug"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "snake_gpt.pt")
BOARD_SIZE = 12
# 多帧序列 L=2015，attention 矩阵与 L² 和 batch 成正比
# M4 Pro 48GB + fp16 autocast，batch=512 实测 MPS 内存仅几百MB；
'''
batch=  32:   199ms/step, 1104 steps, epoch≈219s  (3.7分钟)
  batch=  64:   542ms/step,  552 steps, epoch≈299s  (5.0分钟)
  batch= 128:   611ms/step,  276 steps, epoch≈169s  (2.8分钟)
  batch= 256:  1144ms/step,  138 steps, epoch≈158s  (2.6分钟) ← 最优
  batch= 512:  8298ms/step,   69 steps, epoch≈573s  (9.6分钟) ← 最差

  batch=512 是最差选择。MPS 处理大矩阵效率断崖式下降——batch 从 256 到 512，per-step 时间从 1.1s 暴涨到 8.3s（7.5 倍），但 step 数只减半，总时间反而更长。

  batch=256 是最优点，每 epoch 约 2.6 分钟，比 batch=32 快 20%，比 batch=512 快 3.6 倍。
'''
BATCH_SIZE = 256
GRAD_ACCUM_STEPS = 1  # 等效 batch_size = 32 × 1 = 32
EPOCHS = 100
LEARNING_RATE = 3e-4
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class SnakeDataset(Dataset):
    """按文件分组（每个文件一局），取连续 N_FRAMES 条记录拼成多帧样本。"""

    def __init__(self, data_dir: str):
        self.samples = []
        # 每个文件就是一局游戏，按文件分组防止跨局拼接
        for filename in os.listdir(data_dir):
            if not filename.endswith(".jsonl"):
                continue
            records = []
            with open(os.path.join(data_dir, filename)) as f:
                for line in f:
                    record = json.loads(line)
                    records.append(record)
            # 局内按 tick 排序
            records.sort(key=lambda r: r["tick"])
           # 滑动窗口取连续 N_FRAMES 条作为一个样本
            for i in range(len(records) - N_FRAMES + 1):
                frames = records[i : i + N_FRAMES]
                input_ids, act_positions = frames_to_tokens(frames)
                # 每个 ACT 位置对应那一帧的 action
                targets = [action_to_token_id(frames[j]["action"]) for j in range(N_FRAMES)]
                self.samples.append((input_ids, act_positions, targets))
        print(f"加载 {len(self.samples)} 条样本，来自 {data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        input_ids, act_positions, targets = self.samples[idx]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(act_positions, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # 1. 加载数据
    dataset = SnakeDataset(DATA_DIR)
    if len(dataset) == 0:
        print("错误：没有训练数据！请先运行 record_play.py 录制数据。")
        sys.exit(1)
    # num_workers=0：数据已全部预加载到内存，无需子进程，避免 fork 额外内存开销
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 打印动作分布统计
    from collections import Counter
    action_counts = Counter()
    for _, _, targets in dataset.samples:
        for t in targets:
            action_counts[t] += 1
    print("动作分布:")
    for aid, cnt in sorted(action_counts.items()):
        print(f"  {ID_TO_TOKEN[aid]}: {cnt} ({cnt/len(dataset)*100:.1f}%)")

    print(f"使用设备: {DEVICE}")

    # 2. 实例化模型
    model = SnakeGPT(
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
    ).to(DEVICE)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # 3. 训练循环
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for step, (batch_input, batch_act_pos, batch_target) in enumerate(dataloader):
            # 数据搬到 MPS
            batch_input = batch_input.to(DEVICE)
            batch_act_pos = batch_act_pos.to(DEVICE)
            batch_target = batch_target.to(DEVICE)

            # fp16 autocast：前向传播用半精度，激活内存减半
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16):
                logits = model(batch_input, batch_act_pos[0].tolist())  # (B, n_acts, vocab_size)
                # 多位置 loss：把 (B, n_acts, V) 和 (B, n_acts) 展平后算交叉熵取平均
                loss = criterion(logits.view(-1, VOCAB_SIZE), batch_target.view(-1))

            # 梯度归一化：保证累积 N 步后等效 batch_size 的梯度量级
            loss = loss / GRAD_ACCUM_STEPS

            # 反向传播：算所有参数梯度
            loss.backward()

            # 梯度累积：每 GRAD_ACCUM_STEPS 步才更新一次参数
            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                # 梯度裁剪：防止梯度爆炸导致 NaN
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            n_batches += 1

            # 断开中间 tensor 引用，让 MPS allocator 能回收激活内存
            del logits, loss

        avg_loss = total_loss / max(n_batches, 1)
        # epoch 结束：先 del 剩余 batch 引用，再 GC + empty_cache 真正释放回系统
        del batch_input, batch_act_pos, batch_target
        import gc
        gc.collect()
        # 每个 epoch 结束后释放 MPS 缓存碎片，防止 50 epoch 累积导致系统内存压力
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
        mps_mem = ""
        if DEVICE.type == "mps":
            mps_mem = f"  mps_mem={torch.mps.current_allocated_memory() / 1024 / 1024:.0f}MB"
        print(f"Epoch {epoch+1:3d}/{EPOCHS}  loss={avg_loss:.4f}{mps_mem}")

    # 4. 保存模型参数
    # 保存前搬到 CPU，确保加载时不受设备限制
    model = model.to("cpu")
    torch.save({
        "model_state_dict": model.state_dict(),
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "board_size": BOARD_SIZE,
    }, CHECKPOINT_PATH)
    print(f"模型已保存到 {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
