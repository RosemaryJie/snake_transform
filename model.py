from __future__ import annotations

import torch
import torch.nn as nn

from tokenizer import VOCAB_SIZE


class SnakeGPT(nn.Module):
    """GPT 式 decoder-only Transformer：预测贪吃蛇动作。

    序列结构: <BOS> [<DIR> <格子*N²> <ACT> <action>]×(n-1) <DIR> <格子*N²> <ACT>
    在所有 <ACT> 位置算 loss，预测每个帧的动作 token。
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 2500,
    ):
        super().__init__()
        # token embedding：查表，把 token id 变成 d_model 维向量
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # 可学习位置编码：注入每个 token 在序列中的位置信息
        self.pos_embedding = nn.Embedding(max_len, d_model)

        # Transformer encoder（decoder-only 用 causal mask 即可）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1,
        )
        # is_causal=True: 让 PyTorch 内部高效处理 causal mask
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # LM Head：把 <ACT> 位置的 hidden state 映射回词表大小
        self.lm_head = nn.Linear(d_model, vocab_size)

        self.d_model = d_model
        self._causal_mask = None  # 延迟初始化，避免 __init__ 时就分配 MPS 显存

    def forward(self, input_ids: torch.Tensor, act_positions: list[int]) -> torch.Tensor:
        """前向传播：返回所有 <ACT> 位置的 logits。

        Args:
            input_ids: (B, L) token id 序列
            act_positions: 所有 <ACT> 在序列中的位置列表
        Returns:
            logits: (B, n_acts, vocab_size) 每个 <ACT> 位置对每个 token 的打分
        """
        B, L = input_ids.shape

        # 1. token embedding (查表)
        tok_emb = self.token_embedding(input_ids)  # (B, L, d_model)

        # 2. 加位置编码 (注入位置信息)
        positions = torch.arange(L, device=input_ids.device)
        pos_emb = self.pos_embedding(positions)  # (L, d_model)
        x = tok_emb + pos_emb  # (B, L, d_model)

        # 3. causal attention: 预分配 bool mask，避免每次 forward 重复分配导致 MPS 缓存堆积
        if self._causal_mask is None or self._causal_mask.shape[0] < L:
            self._causal_mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=input_ids.device))
        x = self.transformer(x, mask=self._causal_mask, is_causal=True)  # (B, L, d_model)

        # 4. 取所有 <ACT> 位置的 hidden state
        act_pos_tensor = torch.tensor(act_positions, device=input_ids.device)  # (n_acts,)
        h_acts = x[:, act_pos_tensor, :]  # (B, n_acts, d_model)

        # 5. LM Head → logits
        logits = self.lm_head(h_acts)  # (B, n_acts, vocab_size)

        return logits
