from __future__ import annotations

import pygame

from snake_env import SnakeEnv

CELL_SIZE = 28  # 每格像素大小
PANEL_HEIGHT = 50  # 底部分数面板高度

# 配色：深色主题 + 亮色蛇身
BG_COLOR = (15, 15, 20)
GRID_LIGHT = (25, 25, 32)   # 棋盘格浅色
GRID_DARK = (20, 20, 26)    # 棋盘格深色
GRID_LINE = (30, 30, 38)    # 棋盘格线
SNAKE_HEAD = (80, 220, 100)  # 蛇头亮绿
SNAKE_BODY_DARK = (30, 130, 50)   # 蛇尾深绿
SNAKE_BODY_LIGHT = (60, 190, 80)  # 蛇身亮绿
FOOD_COLOR = (230, 70, 70)       # 食物红色
FOOD_HIGHLIGHT = (255, 180, 180)  # 食物高光
EYE_WHITE = (255, 255, 255)
EYE_BLACK = (0, 0, 0)
TEXT_COLOR = (220, 220, 220)
PANEL_BG = (20, 20, 28)
PANEL_BORDER = (40, 40, 50)


def _lerp_color(c1, c2, t):
    """线性插值两个颜色，t=0 返回 c1，t=1 返回 c2。"""
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _draw_rounded_rect(screen, color, rect, radius):
    """画圆角矩形。"""
    pygame.draw.rect(screen, color, rect, border_radius=radius)


def _draw_snake_head(screen, rect, direction):
    """画蛇头：圆角方块 + 两只眼睛，眼睛位置随方向变化。"""
    _draw_rounded_rect(screen, SNAKE_HEAD, rect, radius=6)

    cx, cy = rect.centerx, rect.centery
    offset = 5
    eye_r = 3
    pupil_r = 2

    if direction in ("UP", "DOWN"):
        eye_y = cy - offset if direction == "UP" else cy + offset
        eye1 = (cx - offset, eye_y)
        eye2 = (cx + offset, eye_y)
    else:
        eye_x = cx - offset if direction == "LEFT" else cx + offset
        eye1 = (eye_x, cy - offset)
        eye2 = (eye_x, cy + offset)

    pygame.draw.circle(screen, EYE_WHITE, eye1, eye_r)
    pygame.draw.circle(screen, EYE_WHITE, eye2, eye_r)
    pygame.draw.circle(screen, EYE_BLACK, eye1, pupil_r)
    pygame.draw.circle(screen, EYE_BLACK, eye2, pupil_r)


def _draw_food(screen, rect):
    """画食物：红色圆球 + 高光。"""
    cx, cy = rect.centerx, rect.centery
    radius = CELL_SIZE // 2 - 3
    pygame.draw.circle(screen, FOOD_COLOR, (cx, cy), radius)
    hl_offset = radius // 3
    pygame.draw.circle(screen, FOOD_HIGHLIGHT, (cx - hl_offset, cy - hl_offset), radius // 3)


def render(screen: pygame.Surface, env: SnakeEnv) -> None:
    """把 env 的棋盘画到 pygame 窗口。"""
    screen.fill(BG_COLOR)
    board = env.get_board()
    n = env.board_size

    # 棋盘区域：交替深浅色棋盘格底色 + 圆角蛇身 + 蛇头眼睛 + 食物高光
    for y in range(n):
        for x in range(n):
            rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            val = board[y][x]

            # 棋盘格底色
            base_color = GRID_LIGHT if (x + y) % 2 == 0 else GRID_DARK
            pygame.draw.rect(screen, base_color, rect)
            pygame.draw.rect(screen, GRID_LINE, rect, 1)

            if val == 2:
                _draw_snake_head(screen, rect, env.get_direction())
            elif val == 1:
                # 蛇身渐变色：越靠近尾巴越深
                body_idx = 0
                for i, (sx, sy) in enumerate(env.snake):
                    if sx == x and sy == y:
                        body_idx = i
                        break
                t = min(body_idx / max(len(env.snake), 1), 1.0)
                body_color = _lerp_color(SNAKE_BODY_LIGHT, SNAKE_BODY_DARK, t)
                _draw_rounded_rect(screen, body_color, rect, radius=5)
            elif val == 3:
                _draw_food(screen, rect)

    # 底部分数面板
    panel_rect = pygame.Rect(0, n * CELL_SIZE, n * CELL_SIZE, PANEL_HEIGHT)
    pygame.draw.rect(screen, PANEL_BG, panel_rect)
    pygame.draw.line(screen, PANEL_BORDER, (0, n * CELL_SIZE), (n * CELL_SIZE, n * CELL_SIZE), 2)

    font = pygame.font.SysFont(None, 32)
    score_text = font.render(f"Score: {env.score}", True, TEXT_COLOR)
    screen.blit(score_text, (10, n * CELL_SIZE + 12))

    # 右侧显示当前方向
    dir_text = font.render(f"Dir: {env.get_direction()}", True, TEXT_COLOR)
    screen.blit(dir_text, (n * CELL_SIZE - dir_text.get_width() - 10, n * CELL_SIZE + 12))

    pygame.display.flip()


def get_key_action() -> str | None:
    """读键盘，返回动作或 None（无按键）。"""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit(0)
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP or event.key == pygame.K_w:
                return "UP"
            if event.key == pygame.K_DOWN or event.key == pygame.K_s:
                return "DOWN"
            if event.key == pygame.K_LEFT or event.key == pygame.K_a:
                return "LEFT"
            if event.key == pygame.K_RIGHT or event.key == pygame.K_d:
                return "RIGHT"
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                exit(0)
    return None


def create_window(board_size: int, title: str = "Snake") -> pygame.Surface:
    """创建 pygame 窗口，底部留出空间画分数。"""
    pygame.init()
    width = board_size * CELL_SIZE
    height = board_size * CELL_SIZE + PANEL_HEIGHT
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(title)
    return screen
