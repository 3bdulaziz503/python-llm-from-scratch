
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
# 3. Create Input Data
# ==========================================

batch_size = 3
sequence_length = 5
n_embd = 16

x = torch.randn(batch_size, sequence_length, n_embd)

print("Input Shape:", x.shape)


# ==========================================
# 4. Create Layer Normalization
# ==========================================

layer_norm = nn.LayerNorm(n_embd)


# ==========================================
# 5. Apply Layer Normalization
# ==========================================

output = layer_norm(x)


# ==========================================
# 6. Inspect Results
# ==========================================

print("Output Shape:", output.shape)

print("\nFirst Token Before LayerNorm:")
print(x[0, 0])

print("\nFirst Token After LayerNorm:")
print(output[0, 0])

print("\nMean After LayerNorm:")
print(output[0, 0].mean())

print("\nStandard Deviation After LayerNorm:")
print(output[0, 0].std(unbiased=False))

