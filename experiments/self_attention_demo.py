import torch

# Create Query
Q = torch.tensor([1.0, 2.0])

# Create Key
K = torch.tensor([3.0, 4.0])

# Calculate attention score
score = torch.dot(Q, K)

print("Attention Score:", score)

# ==========================================
# 2. SOFTMAX
# ==========================================

scores = torch.tensor([2.0, 4.0, 6.0])

weights = torch.softmax(scores, dim=0)

print("Scores:", scores)
print("Attention Weights:", weights)
print("Sum of Weights:", weights.sum())

# ==========================================
# 3. WEIGHTED SUM
# ==========================================

values = torch.tensor([10.0, 20.0, 30.0])

output = torch.sum(weights * values)

print("Values:", values)
print("Weighted Sum:", output)

