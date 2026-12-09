
import torch

# 1. Create training data
data = torch.tensor([10, 20, 30, 40, 50, 60, 70, 80])

# 2. Define context length
block_size = 4

# 3. Select a random starting position
start = torch.randint(0, len(data) - block_size, (1,))
start = start.item()

# 4. Extract a sequence with one extra token
chunk = data[start : start + block_size + 1]

# 5. Create input and target
x = chunk[:-1]
y = chunk[1:]

# 6. Display results
print("Chunk:", chunk)

print("Input (X):", x)

print("Target (Y):", y)

print("Input Shape:", x.shape)

print("Target Shape:", y.shape)
