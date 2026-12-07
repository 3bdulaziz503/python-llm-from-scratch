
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

batch_size = 2
sequence_length = 4
n_embd = 12

x = torch.randn(batch_size, sequence_length, n_embd)

print("Input Shape:", x.shape)


# ==========================================
# 4. Create a Simple Neural Network
# ==========================================

sublayer = nn.Linear(n_embd, n_embd)

sublayer_output = sublayer(x)

print("Sublayer Output Shape:", sublayer_output.shape)


# ==========================================
# 5. Apply Residual Connection
# ==========================================

output = x + sublayer_output

print("Final Output Shape:", output.shape)


# ==========================================
# 6. Inspect the Results
# ==========================================

print("\nFirst Token - Original Input:")
print(x[0, 0])

print("\nFirst Token - Sublayer Output:")
print(sublayer_output[0, 0])

print("\nFirst Token - Residual Output:")
print(output[0, 0])


# ==========================================
# 7. Verify Residual Connection
# ==========================================

expected_output = x + sublayer_output

print("\nResidual Connection Correct:",
      torch.allclose(output, expected_output))
