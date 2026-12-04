
import torch


# ==========================================
# 1. CREATE A CAUSAL MASK
# ==========================================

block_size = 4

mask = torch.tril(
    torch.ones(block_size, block_size)
)

print("Causal Mask:")
print(mask)


# ==========================================
# 2. CREATE ATTENTION SCORES
# ==========================================

scores = torch.randn(block_size, block_size)

print("\nOriginal Scores:")
print(scores)


# ==========================================
# 3. APPLY CAUSAL MASK
# ==========================================

masked_scores = scores.masked_fill(
    mask == 0,
    float("-inf")
)

print("\nMasked Scores:")
print(masked_scores)


# ==========================================
# 4. APPLY SOFTMAX
# ==========================================

attention_weights = torch.softmax(
    masked_scores,
    dim=-1
)

print("\nAttention Weights:")
print(attention_weights)


# ==========================================
# 5. CHECK ROW SUMS
# ==========================================

print("\nRow Sums:")
print(attention_weights.sum(dim=-1))

