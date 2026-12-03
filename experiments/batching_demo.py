
import torch

# Sample encoded data
data = torch.tensor([1, 0, 2, 2, 3])

# Define batch parameters
batch_size = 2
block_size = 3

# Generate two starting positions
ix = torch.tensor([0, 1])

# Create input and target batches
x = torch.stack([data[i:i + block_size] for i in ix])

y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])

# Display results
print("Input X:")
print(x)

print("\nTarget Y:")
print(y)

print("\nX shape:", x.shape)
print("Y shape:", y.shape)
