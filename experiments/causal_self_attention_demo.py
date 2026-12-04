
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. CONFIGURATION
# ==========================================

batch_size = 1
sequence_length = 4
embedding_dim = 8

torch.manual_seed(42)


# ==========================================
# 2. INPUT
# ==========================================

X = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim
)


# ==========================================
# 3. CREATE Q, K, V
# ==========================================

W_query = nn.Linear(embedding_dim, embedding_dim)
W_key = nn.Linear(embedding_dim, embedding_dim)
W_value = nn.Linear(embedding_dim, embedding_dim)

Q = W_query(X)
K = W_key(X)
V = W_value(X)


# ==========================================
# 4. CALCULATE ATTENTION SCORES
# ==========================================

scores = Q @ K.transpose(-2, -1)

scores = scores / (embedding_dim ** 0.5)


# ==========================================
# 5. CREATE CAUSAL MASK
# ==========================================

mask = torch.tril(
    torch.ones(sequence_length, sequence_length)
)

mask = mask.bool()


# ==========================================
# 6. APPLY CAUSAL MASK
# ==========================================

masked_scores = scores.masked_fill(
    ~mask,
    float("-inf")
)


# ==========================================
# 7. SOFTMAX
# ==========================================

attention_weights = F.softmax(
    masked_scores,
    dim=-1
)


# ==========================================
# 8. CALCULATE OUTPUT
# ==========================================

output = attention_weights @ V


# ==========================================
# 9. PRINT RESULTS
# ==========================================

print("X shape:", X.shape)
print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)

print("\nScores shape:", scores.shape)
print("Attention Weights shape:", attention_weights.shape)
print("Output shape:", output.shape)

print("\nCausal Mask:")
print(mask)

print("\nAttention Weights:")
print(attention_weights)

print("\nOutput:")
print(output)

print("\nRow Sums:")
print(attention_weights.sum(dim=-1))

