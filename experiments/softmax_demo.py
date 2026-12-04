import torch
import torch.nn.functional as F

# 1. Define attention scores
scores = torch.tensor([2.0, 4.0, 6.0])

# 2. Apply Softmax
attention_weights = F.softmax(scores, dim=0)

# 3. Display results
print("Scores:", scores)
print("Attention Weights:", attention_weights)
print("Sum:", attention_weights.sum())

