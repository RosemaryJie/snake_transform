from __future__ import annotations

import json
import os
import time

import pygame

from snake_env import SnakeEnv
from snake_visual import create_window, render

DATA_DIR = "data"
BOARD_SIZE = 12
FPS = 4


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    env = SnakeEnv(BOARD_SIZE)
    screen = create_window(BOARD_SIZE, "Snake - Record Mode")
    clock = pygame.time.Clock()

    records = []
    tick = 0

    print("录制模式：方向键/WASD 控制，ESC 退出")
    print(f"每局保存到 {DATA_DIR}/play_*.jsonl")
    print("按 ENTER 开始录制...")

    # 等待用户按 ENTER 再开始，避免一运行就进入游戏导致手忙脚乱
    waiting_to_start = True
    while waiting_to_start:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
                if event.key == pygame.K_RETURN:
                    waiting_to_start = False

    while True:
        clock.tick(FPS)

        # 读键盘：ESC/QUIT 时跳出循环保存数据，无按键时保持当前方向
        action = env.direction
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.game_over = True
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    env.game_over = True
                    break
                if event.key in (pygame.K_UP, pygame.K_w):
                    action = "UP"
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    action = "DOWN"
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    action = "LEFT"
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    action = "RIGHT"
        if env.game_over:
            break

        # 记录这一帧：棋盘 + 方向 + 动作
        board = env.get_board()
        direction = env.get_direction()
        records.append({
            "tick": tick,
            "board": board,
            "direction": direction,
            "action": action,
            "score": env.score,
        })

        # 执行动作
        game_over, score = env.step(action)
        render(screen, env)
        tick += 1

        if game_over:
            break

    # 游戏结束（正常结束或 ESC 退出）都保存已录制数据
    filename = os.path.join(DATA_DIR, f"play_{int(time.time())}.jsonl")
    with open(filename, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"录制结束! Score={env.score}, {len(records)} 条记录, 已保存到 {filename}")

    pygame.quit()


if __name__ == "__main__":
    main()
