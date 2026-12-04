import torch

# 1. Define attention weights
attention_weights = torch.tensor([
    0.0159,
    0.1173,
    0.8668
])

# 2. Define values
values = torch.tensor([
    10.0,
    20.0,
    30.0
])

# 3. Calculate weighted sum
weighted_sum = torch.sum(
    attention_weights * values
)

# 4. Display results
print("Attention Weights:", attention_weights)
print("Values:", values)
print("Weighted Sum:", weighted_sum)

