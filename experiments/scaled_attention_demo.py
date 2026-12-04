import torch
import math

# 1. Define Query
Q = torch.tensor([2.0, 3.0, 4.0])

# 2. Define Key
K = torch.tensor([1.0, 2.0, 3.0])

# 3. Calculate Dot Product
attention_score = torch.dot(Q, K)

# 4. Calculate Key dimension
d_k = K.size(0)

# 5. Scale the Attention Score
scaled_score = attention_score / math.sqrt(d_k)

# 6. Display results
print("Attention Score:", attention_score)
print("Key Dimension:", d_k)
print("Square Root of d_k:", math.sqrt(d_k))
print("Scaled Attention Score:", scaled_score)

