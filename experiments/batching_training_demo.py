
import torch

# 1. Create training data
data = torch.tensor([
    10, 20, 30, 40, 50, 60, 70, 80,
    90, 100, 110, 120, 130, 140, 150, 160
])

# 2. Define batch and context sizes
batch_size = 4
block_size = 4

# 3. Select random starting positions
ix = torch.randint(
    0,
    len(data) - block_size,
    (batch_size,)
)

# 4. Create input sequences
x = torch.stack([
    data[i : i + block_size]
    for i in ix
])

# 5. Create target sequences
y = torch.stack([
    data[i + 1 : i + block_size + 1]
    for i in ix
])

# 6. Display results
print("Starting Positions:")
print(ix)

print("\nInput (X):")
print(x)

print("\nTarget (Y):")
print(y)

print("\nInput Shape:", x.shape)
print("Target Shape:", y.shape)
