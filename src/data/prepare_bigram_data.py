
# ==========================================
# 1. استيراد المكتبات
# ==========================================

import torch

# استيراد أدوات الترميز
from src.tokenizer.character_tokenizer import (
    encode,
    decode,
    vocab_size
)

# استيراد مسارات المشروع
from pathlib import Path


# ==========================================
# 2. تحديد مسارات البيانات
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"

VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"


# ==========================================
# 3. قراءة بيانات التدريب
# ==========================================

with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    train_text = file.read()


# ==========================================
# 4. قراءة بيانات التحقق
# ==========================================

with open(VALIDATION_PATH, "r", encoding="utf-8") as file:
    validation_text = file.read()


# ==========================================
# 5. تحويل النصوص إلى Token IDs
# ==========================================

train_ids = encode(train_text)

validation_ids = encode(validation_text)


# ==========================================
# 6. تحويل Token IDs إلى PyTorch Tensors
# ==========================================

train_data = torch.tensor(train_ids, dtype=torch.long)

validation_data = torch.tensor(validation_ids, dtype=torch.long)


# ==========================================
# 7. عرض معلومات البيانات
# ==========================================

print("=" * 50)
print("BIGRAM DATA PREPARATION")
print("=" * 50)

print("\nVocabulary Size:")
print(vocab_size)

print("\nTraining Data Shape:")
print(train_data.shape)

print("\nValidation Data Shape:")
print(validation_data.shape)

print("\nFirst 20 Training Token IDs:")
print(train_data[:20])

print("\nDecoded First 20 Tokens:")
print(decode(train_data[:20].tolist()))

print("\nData Type:")
print(train_data.dtype)
