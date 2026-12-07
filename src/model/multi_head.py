
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Attention Dropout
        self.dropout = nn.Dropout(dropout)

        # Causal Mask
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Create Query, Key, and Value
        key = self.key(x)
        query = self.query(x)
        value = self.value(x)

        # Calculate Attention Scores
        scores = query @ key.transpose(-2, -1)

        # Scale Attention Scores
        scores = scores * (key.shape[-1] ** -0.5)

        # Apply Causal Mask
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Apply Softmax
        weights = F.softmax(scores, dim=-1)

        # Apply Attention Dropout
        weights = self.dropout(weights)

        # Calculate Attention Output
        output = weights @ value

        return output


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        num_heads,
        n_embd,
        head_size,
        block_size,
        dropout
    ):
        super().__init__()

        # Create Independent Attention Heads
        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout)
            for _ in range(num_heads)
        ])

        # Projection Layer
        self.proj = nn.Linear(
         num_heads * head_size,
         n_embd
        )

        # Projection Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # Run all attention heads
        outputs = [
            head(x)
            for head in self.heads
        ]

        # Concatenate all head outputs
        combined = torch.cat(outputs, dim=-1)

        # Apply Projection
        output = self.proj(combined)

        # Apply Projection Dropout
        output = self.dropout(output)

        return output
