
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. CONFIGURATION
# ==========================================

batch_size = 2
block_size = 4
n_embd = 12
head_size = 4


# ==========================================
# 2. SINGLE HEAD ATTENTION
# ==========================================

class Head(nn.Module):

    def __init__(self, n_embd, head_size):
        super().__init__()

        # Query, Key, Value projections
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Causal Mask
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Create Query, Key, Value
        key = self.key(x)
        query = self.query(x)
        value = self.value(x)

        # Calculate Attention Scores
        scores = query @ key.transpose(-2, -1)

        # Scale Attention Scores
        scores = scores * (key.shape[-1] ** -0.5)

        # Apply Causal Masking
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float('-inf')
        )

        # Calculate Attention Weights
        weights = F.softmax(scores, dim=-1)

        # Weighted Sum
        output = weights @ value

        # Print Tensor Shapes
        print("Input:", x.shape)
        print("Query:", query.shape)
        print("Key:", key.shape)
        print("Value:", value.shape)
        print("Scores:", scores.shape)
        print("Weights:", weights.shape)
        print("Output:", output.shape)

        return output


# ==========================================
# 3. CREATE INPUT
# ==========================================

x = torch.randn(batch_size, block_size, n_embd)

print("\n========== INPUT ==========")
print("Input Shape:", x.shape)


# ==========================================
# 4. CREATE AND RUN HEAD
# ==========================================

head = Head(n_embd, head_size)

print("\n========== SINGLE HEAD ATTENTION ==========")

output = head(x)


# ==========================================
# 5. FINAL OUTPUT
# ==========================================

print("\n========== FINAL OUTPUT ==========")
print("Output Shape:", output.shape)
print(output)

