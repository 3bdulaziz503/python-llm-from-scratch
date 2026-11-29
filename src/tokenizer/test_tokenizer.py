
from pathlib import Path

from tokenizer import CharacterTokenizer


# تحديد مسار المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# مسار بيانات التدريب الإنجليزية
TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "train.txt"
)

# قراءة بيانات التدريب
with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    training_text = file.read()


# إنشاء كائن Tokenizer
tokenizer = CharacterTokenizer(training_text)


# اختبار الترميز وفك الترميز
sample_text = "Hello, Shakespeare!"

encoded = tokenizer.encode(sample_text)
decoded = tokenizer.decode(encoded)


# عرض النتائج
print("=" * 50)
print("CHARACTER TOKENIZER TEST")
print("=" * 50)

print(f"Vocabulary Size: {tokenizer.vocab_size}")

print("\nOriginal Text:")
print(sample_text)

print("\nEncoded Text:")
print(encoded)

print("\nDecoded Text:")
print(decoded)

print("\nSuccessful:")
print(sample_text == decoded)

# اختبار الأحرف غير المعروفة باستخدام UNK

unknown_sample = "Hello🙂"

unknown_encoded = tokenizer.encode(unknown_sample)
unknown_decoded = tokenizer.decode(unknown_encoded)

print("\nUnknown Character Test:")
print(f"Original: {unknown_sample}")
print(f"Encoded: {unknown_encoded}")
print(f"Decoded: {unknown_decoded}")
print(f"UNK Token ID: {tokenizer.unk_token_id}")
print(f"Vocabulary Size: {tokenizer.vocab_size}")

# اختبار استقلالية كائنات Tokenizer

print("\nTokenizer Independence Test:")

print(f"English Vocabulary Size: {tokenizer.vocab_size}")

print(
    "English UNK Token ID:",
    tokenizer.unk_token_id
)

print("English Tokenizer is working independently.")

# ==========================================
# Tokenizer Independence Test
# ==========================================

# حفظ حجم Vocabulary الإنجليزي
english_vocab_size = tokenizer.vocab_size

# قراءة بيانات التدريب العربية
ARABIC_TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "arabic_train.txt"
)

with open(ARABIC_TRAIN_PATH, "r", encoding="utf-8") as file:
    arabic_training_text = file.read()

# إنشاء كائن Tokenizer عربي
arabic_tokenizer = CharacterTokenizer(arabic_training_text)

# التأكد من أن الكائن الإنجليزي لم يتغير
print("\nTokenizer Independence Test:")

print("English Vocabulary Size:", tokenizer.vocab_size)
print("Arabic Vocabulary Size:", arabic_tokenizer.vocab_size)

print(
    "English Tokenizer Unchanged:",
    tokenizer.vocab_size == english_vocab_size
)

# اختبار كل كائن بصورة مستقلة
print(
    "English Test:",
    tokenizer.decode(tokenizer.encode("Hello"))
    == "Hello"
)

print(
    "Arabic Test:",
    arabic_tokenizer.decode(
        arabic_tokenizer.encode("مرحبا")
    ) == "مرحبا"
)

