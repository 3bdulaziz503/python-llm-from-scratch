
import torch
import torch.nn as nn

# 1. إعدادات التجربة
block_size = 8
embedding_dim = 12

# 2. إنشاء جدول Positional Embeddings
position_embedding_table = nn.Embedding(
    block_size,
    embedding_dim
)

# 3. إنشاء مواقع Tokens
positions = torch.arange(4)

# 4. استخراج Positional Embeddings
position_embeddings = position_embedding_table(positions)

# 5. طباعة النتائج
print("Positions:")
print(positions)

print("\nPosition Embeddings Shape:")
print(position_embeddings.shape)

print("\nPosition Embeddings:")
print(position_embeddings)

