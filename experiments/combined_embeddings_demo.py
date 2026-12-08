
import torch
import torch.nn as nn

# 1. إعدادات التجربة
vocab_size = 100
block_size = 8
embedding_dim = 12

# 2. إنشاء Token Embedding Table
token_embedding_table = nn.Embedding(
    vocab_size,
    embedding_dim
)

# 3. إنشاء Positional Embedding Table
position_embedding_table = nn.Embedding(
    block_size,
    embedding_dim
)

# 4. إنشاء Token IDs
token_ids = torch.tensor([5, 8, 12, 20])

# 5. إنشاء Position IDs
positions = torch.arange(4)

# 6. استخراج Token Embeddings
token_embeddings = token_embedding_table(token_ids)

# 7. استخراج Positional Embeddings
position_embeddings = position_embedding_table(positions)

# 8. دمج النوعين باستخدام الجمع
combined_embeddings = token_embeddings + position_embeddings

# 9. عرض النتائج
print("Token Embeddings Shape:")
print(token_embeddings.shape)

print("\nPosition Embeddings Shape:")
print(position_embeddings.shape)

print("\nCombined Embeddings Shape:")
print(combined_embeddings.shape)
