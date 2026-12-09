
import torch
import torch.nn as nn


# 1. Define batch parameters
batch_size = 2
block_size = 3
vocab_size = 5


# 2. Create sample logits
logits = torch.randn(
    batch_size,
    block_size,
    vocab_size
)


# 3. Create sample targets
targets = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size)
)


# 4. Display original shapes
print("Original Logits Shape:", logits.shape)
print("Original Targets Shape:", targets.shape)


# 5. Flatten logits
logits = logits.reshape(
    batch_size * block_size,
    vocab_size
)


# 6. Flatten targets
targets = targets.reshape(
    batch_size * block_size
)


# 7. Create CrossEntropyLoss
loss_fn = nn.CrossEntropyLoss()


# 8. Calculate loss
loss = loss_fn(logits, targets)


# 9. Display results
print("\nFlattened Logits Shape:", logits.shape)
print("Flattened Targets Shape:", targets.shape)

print("\nTargets:")
print(targets)

print("\nLoss:")
print(loss.item())
