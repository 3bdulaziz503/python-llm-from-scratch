
# ==========================================
# 1. Import PyTorch
# ==========================================

import torch
import torch.nn as nn


# ==========================================
# 2. Set Random Seed
# ==========================================

torch.manual_seed(42)


# ==========================================
# 3. Define Dimensions
# ==========================================

batch_size = 2
sequence_length = 4
n_embd = 12

# Expand the embedding dimension by 4 times
hidden_dim = 4 * n_embd


# ==========================================
# 4. Create Input Data
# ==========================================

x = torch.randn(batch_size, sequence_length, n_embd)

print("Input Shape:", x.shape)


# ==========================================
# 5. Build Feed Forward Network
# ==========================================

feed_forward = nn.Sequential(

    # First Linear Layer: 12 -> 48
    nn.Linear(n_embd, hidden_dim),

    # GELU Activation
    nn.GELU(),

    # Second Linear Layer: 48 -> 12
    nn.Linear(hidden_dim, n_embd)

)


# ==========================================
# 6. Apply Feed Forward Network
# ==========================================

output = feed_forward(x)


# ==========================================
# 7. Inspect Results
# ==========================================

print("\nHidden Dimension:", hidden_dim)

print("\nOutput Shape:", output.shape)

print("\nFirst Token - Input:")
print(x[0, 0])

print("\nFirst Token - Output:")
print(output[0, 0])
