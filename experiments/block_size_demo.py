
import torch

# Sample data
data = torch.arange(100)

# Fixed batch size
batch_size = 4

# Test different context window sizes
block_sizes = [4, 8, 16, 32]

for block_size in block_sizes:

    # Select random starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Create inputs and targets
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    # Display results
    print(f"\nBlock Size: {block_size}")
    print("X Shape:", x.shape)
    print("Y Shape:", y.shape)
    print("Prediction positions:", x.numel())
