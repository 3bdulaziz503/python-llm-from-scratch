
import torch


# 1. Create sample encoded data
data = torch.tensor([1, 0, 2, 2, 3])


# 2. Define batch parameters
batch_size = 2
block_size = 3


# 3. Set random seed for reproducibility
torch.manual_seed(42)


# 4. Create get_batch function
def get_batch(data, batch_size, block_size):
    """
    Generate a random batch of input and target sequences.

    Args:
        data: Encoded training data.
        batch_size: Number of sequences in the batch.
        block_size: Number of tokens in each sequence.

    Returns:
        x: Input sequences.
        y: Target sequences shifted by one token.
    """

    # Select random starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Create input sequences
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    # Create target sequences
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y


# 5. Generate a batch
x, y = get_batch(data, batch_size, block_size)


# 6. Verify results
assert x.shape == (batch_size, block_size)
assert y.shape == (batch_size, block_size)
assert torch.equal(x[:, 1:], y[:, :-1])


# 7. Display results
print("Starting positions:")
print(torch.tensor([0])) if False else None

print("\nInput X:")
print(x)

print("\nTarget Y:")
print(y)

print("\nX shape:", x.shape)
print("Y shape:", y.shape)

print("\nTarget shifting verification: PASSED")
print("Shape verification: PASSED")
