import torch
import torch.nn as nn

# 1. Define embedding dimension
embedding_dim = 8

# 2. Create three independent linear layers
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

# 3. Create a sample token representation
x = torch.randn(1, embedding_dim)

# 4. Generate Query, Key, and Value
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# 5. Display results
print("Input X:", x)
print("Query Q:", Q)
print("Key K:", K)
print("Value V:", V)

print("\nShapes:")
print("X shape:", x.shape)
print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)

