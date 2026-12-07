

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.multi_head import MultiHeadAttention

# ==========================================
# 1. CONFIGURATION
# ==========================================

batch_size = 2
block_size = 4
n_embd = 12

num_heads = 3
head_size = n_embd // num_heads

dropout = 0.2





# ==========================================
# 4. CREATE INPUT
# ==========================================

x = torch.randn(batch_size, block_size, n_embd)

print("Input Shape:", x.shape)
print("Number of Heads:", num_heads)
print("Head Size:", head_size)


# ==========================================
# 5. RUN MULTI-HEAD ATTENTION
# ==========================================

multi_head = MultiHeadAttention(
    num_heads,
    n_embd,
    head_size,
    block_size,
    dropout
)

output = multi_head(x)


# Get the three attention heads
head_1 = multi_head.heads[0]
head_2 = multi_head.heads[1]
head_3 = multi_head.heads[2]


# Check whether Query weights share the same memory
print("\n========== HEAD INDEPENDENCE ==========")

print(
    "Head 1 and Head 2 share Query weights:",
    head_1.query.weight.data_ptr()
    == head_2.query.weight.data_ptr()
)

print(
    "Head 1 and Head 3 share Query weights:",
    head_1.query.weight.data_ptr()
    == head_3.query.weight.data_ptr()
)


# ==========================================
# 6. FINAL OUTPUT
# ==========================================

print("\n========== MULTI-HEAD ATTENTION ==========")

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print(output)


# ==========================================
# 7. TEST DROPOUT
# ==========================================

print("\n========== DROPOUT TEST ==========")

# Training Mode
multi_head.train()

train_output_1 = multi_head(x)
train_output_2 = multi_head(x)

print(
    "Training outputs are equal:",
    torch.allclose(train_output_1, train_output_2)
)

# Evaluation Mode
multi_head.eval()

eval_output_1 = multi_head(x)
eval_output_2 = multi_head(x)

print(
    "Evaluation outputs are equal:",
    torch.allclose(eval_output_1, eval_output_2)
)


# ==========================================
# 8. GRADIENT FLOW TEST
# ==========================================

print("\n========== GRADIENT FLOW TEST ==========")

# Enable training mode
multi_head.train()

# Clear old gradients
multi_head.zero_grad(set_to_none=True)

# Forward pass
output = multi_head(x)

# Create a simple loss for this experiment
loss = output.mean()

# Backward pass
loss.backward()

# Check gradients in every head
for i, head in enumerate(multi_head.heads):

    print(f"\nHead {i + 1}:")

    print(
        "Query gradient exists:",
        head.query.weight.grad is not None
    )

    print(
        "Key gradient exists:",
        head.key.weight.grad is not None
    )

    print(
        "Value gradient exists:",
        head.value.weight.grad is not None
    )


# Check projection gradient
print(
    "\nProjection gradient exists:",
    multi_head.proj.weight.grad is not None
)

