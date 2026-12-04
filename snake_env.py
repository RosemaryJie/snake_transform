from __future__ import annotations

import random


class SnakeEnv:
    """贪吃蛇核心逻辑：棋盘、蛇、食物、碰撞检测、tick步进。不含渲染。"""

    DIRS = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }
    # 不能180度掉头
    OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}

    def __init__(self, board_size: int = 20):
        self.board_size = board_size
        self.reset()

    def reset(self) -> None:
        cx, cy = self.board_size // 2, self.board_size // 2
        # 蛇用列表存坐标，head 在 index 0
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction = "RIGHT"
        self.score = 0
        self.game_over = False
        self._place_food()

    def _place_food(self) -> None:
        empty = [
            (x, y)
            for y in range(self.board_size)
            for x in range(self.board_size)
            if (x, y) not in self.snake
        ]
        if not empty:
            self.game_over = True  # 棋盘填满，游戏胜利
            return
        self.food = random.choice(empty)

    def _is_collision(self, pos: tuple[int, int]) -> bool:
        x, y = pos
        if x < 0 or x >= self.board_size or y < 0 or y >= self.board_size:
            return True
        if pos in self.snake:
            return True
        return False

    def step(self, action: str) -> tuple[bool, int]:
        """执行一个 tick：更新蛇位置，判断吃食物/碰撞，返回 (game_over, score)。"""
        if self.game_over:
            return True, self.score

        # 方向校验：不能180度掉头，无按键时保持当前方向
        if action not in self.DIRS:
            action = self.direction
        if action == self.OPPOSITE.get(self.direction):
            action = self.direction
        self.direction = action

        dx, dy = self.DIRS[action]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx, head_y + dy)

        # 碰撞判定：撞墙或撞自身
        if self._is_collision(new_head):
            self.game_over = True
            return True, self.score

        self.snake.insert(0, new_head)

        # 吃食物判定：吃到则不移除尾部（蛇变长），否则移除尾部
        if new_head == self.food:
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()

        return self.game_over, self.score

    def get_board(self) -> list[list[int]]:
        """返回 N*N 二维数组，0=空 1=蛇身 2=蛇头 3=食物。"""
        board = [[0] * self.board_size for _ in range(self.board_size)]
        for i, (x, y) in enumerate(self.snake):
            board[y][x] = 2 if i == 0 else 1
        fx, fy = self.food
        board[fy][fx] = 3
        return board

    def get_direction(self) -> str:
        return self.direction
