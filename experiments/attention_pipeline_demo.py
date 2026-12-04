import torch
import torch.nn.functional as F
import math

# 1. Define Query
Q = torch.tensor([2.0, 3.0, 4.0])

# 2. Define Keys
K = torch.tensor([
    [1.0, 2.0, 3.0],
    [2.0, 1.0, 0.0],
    [1.0, 0.0, 2.0]
])

# 3. Define Values
V = torch.tensor([
    [10.0, 20.0],
    [30.0, 40.0],
    [50.0, 60.0]
])

# 4. Calculate Attention Scores
scores = torch.matmul(K, Q)

# 5. Scale Scores
d_k = Q.size(0)
scaled_scores = scores / math.sqrt(d_k)

# 6. Apply Softmax
attention_weights = F.softmax(scaled_scores, dim=0)

# 7. Calculate Weighted Sum
output = torch.matmul(attention_weights, V)

# 8. Display Results
print("Attention Scores:", scores)
print("Scaled Scores:", scaled_scores)
print("Attention Weights:", attention_weights)
print("Sum of Weights:", attention_weights.sum())
print("Output:", output)

