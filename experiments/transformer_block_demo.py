
import torch

from src.model.transformer_block import TransformerBlock


# ==========================================
# 1. Model Configuration
# ==========================================

torch.manual_seed(42)

batch_size = 2
sequence_length = 4

n_embd = 12
num_heads = 3
head_size = 4

block_size = 8
dropout = 0.2


# ==========================================
# 2. Create Input
# ==========================================

x = torch.randn(
    batch_size,
    sequence_length,
    n_embd
)

print("========== INPUT ==========")
print("Input Shape:", x.shape)


# ==========================================
# 3. Create Transformer Block
# ==========================================

transformer_block = TransformerBlock(
    n_embd=n_embd,
    num_heads=num_heads,
    head_size=head_size,
    block_size=block_size,
    dropout=dropout
)


# ==========================================
# 4. Run Transformer Block
# ==========================================

transformer_block.eval()

with torch.no_grad():
    output = transformer_block(x)


# ==========================================
# 5. Display Results
# ==========================================

print("\n========== TRANSFORMER BLOCK ==========")

print("Number of Attention Heads:", num_heads)
print("Embedding Dimension:", n_embd)
print("Head Size:", head_size)

print("\n========== OUTPUT ==========")

print("Output Shape:", output.shape)

print("\nFirst Token - Input:")
print(x[0, 0])

print("\nFirst Token - Output:")
print(output[0, 0])


# ==========================================
# 6. Verify Shape
# ==========================================

print("\n========== SHAPE VERIFICATION ==========")

print("Input and Output Shapes Match:",
      x.shape == output.shape)
