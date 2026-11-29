
from dbm import error
from dbm import error
from pathlib import Path

from tokenizer import CharacterTokenizer


# تحديد مسار المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# مسار بيانات التدريب العربية
TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "arabic_train.txt"
)

# قراءة البيانات العربية
with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    training_text = file.read()


# إنشاء كائن Tokenizer عربي
tokenizer = CharacterTokenizer(training_text)


# اختيار عينة عربية
sample_text = "اللغة العربية جميلة"

# الترميز وفك الترميز
encoded = tokenizer.encode(sample_text)
decoded = tokenizer.decode(encoded)


# عرض النتائج
print("=" * 50)
print("ARABIC CHARACTER TOKENIZER TEST")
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

# اختبار حرف غير موجود في Vocabulary
unknown_sample = "مرحبا🙂"

print("\nUnknown Character Test:")

try:
    unknown_encoded = tokenizer.encode(unknown_sample)
    print(unknown_encoded)
    unknown_decoded = tokenizer.decode(unknown_encoded)

    print(f"Original: {unknown_sample}")
    print(f"Encoded: {unknown_encoded}")
    print(f"Decoded: {unknown_decoded}")
    print(f"UNK Token ID: {tokenizer.unk_token_id}")
    print(f"Vocabulary Size: {tokenizer.vocab_size}")
    

except KeyError as error:
    print(f"Error: Unknown character {error}")

