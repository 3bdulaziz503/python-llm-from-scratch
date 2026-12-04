import torch

# 1. Define Query
Q = torch.tensor([2.0, 3.0, 4.0])

# 2. Define Key
K = torch.tensor([1.0, 2.0, 3.0])

# 3. Calculate Dot Product
attention_score = torch.dot(Q, K)

# 4. Display results
print("Query:", Q)
print("Key:", K)
print("Attention Score:", attention_score)

