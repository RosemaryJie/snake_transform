from __future__ import annotations


# 词表：15 个 token
# <PAD>=0, <BOS>=1, <DIR_U/D/L/R>=2-5, <E>=6, <S>=7, <H>=8, <F>=9, <ACT>=10,
# <UP/DOWN/LEFT/RIGHT>=11-14
VOCAB = [
    "<PAD>",   # 0
    "<BOS>",   # 1
    "<DIR_U>", # 2
    "<DIR_D>", # 3
    "<DIR_L>", # 4
    "<DIR_R>", # 5
    "<E>",     # 6  empty
    "<S>",     # 7  snake body
    "<H>",     # 8  snake head
    "<F>",     # 9  food
    "<ACT>",   # 10 action marker
    "<UP>",    # 11
    "<DOWN>",  # 12
    "<LEFT>",  # 13
    "<RIGHT>", # 14
]

VOCAB_SIZE = len(VOCAB)
TOKEN_TO_ID = {tok: i for i, tok in enumerate(VOCAB)}
ID_TO_TOKEN = {i: tok for tok, i in TOKEN_TO_ID.items()}

DIR_TOKENS = {"UP": "<DIR_U>", "DOWN": "<DIR_D>", "LEFT": "<DIR_L>", "RIGHT": "<DIR_R>"}
ACTION_TOKENS = {"UP": "<UP>", "DOWN": "<DOWN>", "LEFT": "<LEFT>", "RIGHT": "<RIGHT>"}
ACTION_IDS = {a: TOKEN_TO_ID[t] for a, t in ACTION_TOKENS.items()}

# 棋盘格子值 → token
CELL_TOKENS = {0: "<E>", 1: "<S>", 2: "<H>", 3: "<F>"}

N_FRAMES = 3  # 历史帧数，效果不好可调成 5 或 8


def board_to_tokens(board: list[list[int]], direction: str) -> list[int]:
    """棋盘+方向 → token id 序列（不含 label）。

    结构: <DIR> <格子*N²> <ACT>
    """
    tokens.append(TOKEN_TO_ID[DIR_TOKENS[direction]])
    for row in board:
        for cell in row:
            tokens.append(TOKEN_TO_ID[CELL_TOKENS[cell]])
    tokens.append(TOKEN_TO_ID["<ACT>"])
    return tokens

def frames_to_tokens(frames: list[dict]) -> tuple[list[int], int]:
    """多帧 → token 序列。返回 (input_ids, act_position)。

    结构: <BOS> [<DIR> <格子×N²> <ACT> <action>]×(n-1) <DIR> <格子×N²> <ACT>
    前 n-1 帧包含已知 action，最后一帧只有 <ACT> 不含 action（要预测的）。
    act_positions: 所有 <ACT> 在序列中的位置列表（算 loss 用）。
    """
    tokens = [TOKEN_TO_ID["<BOS>"]]
    act_positions = []
    n = len(frames)
    for i, frame in enumerate(frames):
        # 每帧: <DIR> + 棋盘格子 + <ACT>
        tokens.append(TOKEN_TO_ID[DIR_TOKENS[frame["direction"]]])
        for row in frame["board"]:
            for cell in row:
                tokens.append(TOKEN_TO_ID[CELL_TOKENS[cell]])
        tokens.append(TOKEN_TO_ID["<ACT>"])
        act_positions.append(len(tokens) - 1)
        # 前 n-1 帧: 追加已知 action token；最后一帧不追加（要预测）
        if i < n - 1:
            tokens.append(action_to_token_id(frame["action"]))
    return tokens, act_positions


def action_to_token_id(action: str) -> int:
    return ACTION_IDS[action]


def token_id_to_action(token_id: int) -> str:
    token = ID_TO_TOKEN[token_id]
    for action, act_token in ACTION_TOKENS.items():
        if act_token == token:
            return action
    raise ValueError(f"token_id {token_id} is not an action token")
