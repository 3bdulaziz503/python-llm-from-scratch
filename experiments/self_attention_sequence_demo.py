import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 1. Define dimensions
batch_size = 1
sequence_length = 3
embedding_dim = 4

# 2. Create input embeddings
X = torch.randn(
    batch_size,
    sequence_length,
    embedding_dim
)

# 3. Create three independent linear layers
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

# 4. Generate Q, K, V
Q = query_layer(X)
K = key_layer(X)
V = value_layer(X)

# 5. Calculate attention scores
scores = torch.matmul(
    Q,
    K.transpose(-2, -1)
)

# 6. Scale scores
scaled_scores = scores / math.sqrt(embedding_dim)

# 7. Apply Softmax
attention_weights = F.softmax(
    scaled_scores,
    dim=-1
)

# 8. Calculate attention output
output = torch.matmul(
    attention_weights,
    V
)

# 9. Display shapes
print("X shape:", X.shape)
print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)

print("\nScores shape:", scores.shape)
print("Attention Weights shape:", attention_weights.shape)
print("Output shape:", output.shape)

print("\nAttention Weights:")
print(attention_weights)

print("\nOutput:")
print(output)

