
import torch
import torch.nn as nn

from src.model.multi_head import MultiHeadAttention


# ==========================================
# 1. Feed Forward Network
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        hidden_dim = 4 * n_embd

        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 2. Transformer Block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(
        self,
        n_embd,
        num_heads,
        head_size,
        block_size,
        dropout
    ):
        super().__init__()

        # Multi-Head Attention
        self.attention = MultiHeadAttention(
            num_heads,
            n_embd,
            head_size,
            block_size,
            dropout
        )

        # Feed Forward Network
        self.feed_forward = FeedForward(
            n_embd,
            dropout
        )

        # Layer Normalization
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # First Sub-Block: Attention + Residual
        x = x + self.attention(self.ln1(x))

        # Second Sub-Block: Feed Forward + Residual
        x = x + self.feed_forward(self.ln2(x))

        return x
