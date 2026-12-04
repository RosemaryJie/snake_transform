from __future__ import annotations

import os

import pygame
import torch

from snake_env import SnakeEnv
from snake_visual import create_window, render
from tokenizer import frames_to_tokens, token_id_to_action, ACTION_IDS, N_FRAMES
from model import SnakeGPT

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "snake_gpt.pt")
BOARD_SIZE = 12
FPS = 10


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def main():
    # 1. 加载模型
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"错误：找不到模型文件 {CHECKPOINT_PATH}")
        print("请先运行 train.py 训练模型。")
        return

    ckpt = torch.load(CHECKPOINT_PATH, weights_only=False)
    model = SnakeGPT(
        d_model=ckpt.get("d_model", 128),
        n_layers=ckpt.get("n_layers", 4),
        n_heads=ckpt.get("n_heads", 4),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"模型加载完成 (设备: {DEVICE})，开始 AI 对局...")

    # 2. 初始化环境和窗口
    env = SnakeEnv(BOARD_SIZE)
    screen = create_window(BOARD_SIZE, "Snake - AI Play")
    clock = pygame.time.Clock()

    # 维护最近 N_FRAMES 帧的历史，不足时用初始状态补齐
    history = []

    while not env.game_over:
        clock.tick(FPS)

        # 处理退出事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                return

        # 3. 每帧：记录当前状态到历史，拼成多帧序列送入模型
        board = env.get_board()
        direction = env.get_direction()
        current_frame = {"board": board, "direction": direction, "action": ""}
        # 历史不足 N_FRAMES 时用当前帧补齐
        frames = history[-(N_FRAMES - 1):] + [current_frame]
        while len(frames) < N_FRAMES:
            frames.insert(0, {"board": board, "direction": direction, "action": direction})
        input_ids, act_positions = frames_to_tokens(frames)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            logits = model(input_tensor, act_positions)  # (1, n_acts, vocab_size)

        # 只取 4 个动作 token 的 logits 做 argmax
        action_token_ids = list(ACTION_IDS.values())
        action_logits = logits[0, -1, action_token_ids]  # 取最后一个 ACT 位置, (4,)
        best_idx = action_logits.argmax().item()
        action = token_id_to_action(action_token_ids[best_idx])

        # 记录这一帧的真实动作到历史
        current_frame["action"] = action
        history.append(current_frame)

        # 4. 执行动作，渲染
        env.step(action)
        render(screen, env)

    print(f"AI 对局结束! Score={env.score}")
    print("按 ESC 退出")
    running = True
    while running:
        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.KEYDOWN):
                running = False
    pygame.quit()


if __name__ == "__main__":
    main()
