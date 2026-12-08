
# ==========================================
# 1. Imports
# ==========================================

import torch
import torch.nn as nn

from src.model.transformer_block import TransformerBlock


# ==========================================
# 2. GPT Language Model
# ==========================================

class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size,
        embedding_dim,
        num_heads,
        num_layers,
        dropout
    ):

        super().__init__()

        # 1. Token Embeddings
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # 2. Positional Embeddings
        self.position_embedding_table = nn.Embedding(
            block_size,
            embedding_dim
        )

        # 3. Calculate Head Size
        assert embedding_dim % num_heads == 0, (
            "embedding_dim must be divisible by num_heads"
        )

        head_size = embedding_dim // num_heads

        # 4. Create Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                n_embd=embedding_dim,
                num_heads=num_heads,
                head_size=head_size,
                block_size=block_size,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # 5. Final Layer Normalization
        self.ln_f = nn.LayerNorm(embedding_dim)

        # 6. Language Modeling Head
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

        # Store the maximum context length
        self.block_size = block_size

    # ==========================================
    # 3. Forward Pass
    # ==========================================

    def forward(self, idx):

        # 1. Get input dimensions
        B, T = idx.shape

        # 2. Check sequence length
        if T > self.block_size:
            raise ValueError(
                "Input sequence length exceeds block_size"
            )

        # 3. Token Embeddings
        token_embeddings = self.token_embedding_table(idx)

        # 4. Position IDs
        positions = torch.arange(
            T,
            device=idx.device
        )

        # 5. Positional Embeddings
        position_embeddings = self.position_embedding_table(
            positions
        )

        # 6. Combine Embeddings
        x = token_embeddings + position_embeddings

        # 7. Pass through Transformer Blocks
        for block in self.blocks:
            x = block(x)

        # 8. Final Layer Normalization
        x = self.ln_f(x)

        # 9. Language Modeling Head
        logits = self.lm_head(x)

        return logits

    # ==========================================
    # 4. Autoregressive Generation
    # ==========================================

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        # Repeat the generation process
        for _ in range(max_new_tokens):

            # 1. Keep only the last block_size tokens
            idx_cond = idx[:, -self.block_size:]

            # 2. Get predictions from the model
            logits = self(idx_cond)

            # 3. Get logits from the last position
            logits = logits[:, -1, :]

            # 4. Convert logits into probabilities
            probabilities = torch.softmax(logits, dim=-1)

            # 5. Sample the next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # 6. Append the new token to the sequence
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx
