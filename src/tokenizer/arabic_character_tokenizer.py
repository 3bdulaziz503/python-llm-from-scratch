import unicodedata
from collections import Counter

from pathlib import Path


# 1. تحديد مسار المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "arabic_train.txt"
)


# 2. قراءة بيانات التدريب
with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    text = file.read()


# 3. إنشاء قائمة الأحرف الفريدة
vocabulary = sorted(list(set(text)))


# 4. حساب حجم Vocabulary
vocab_size = len(vocabulary)


# 5. إنشاء قاموس الأحرف إلى أرقام
stoi = {
    character: index
    for index, character in enumerate(vocabulary)
}


# 6. إنشاء قاموس الأرقام إلى أحرف
itos = {
    index: character
    for index, character in enumerate(vocabulary)
}


# 7. فحص الأحرف غير الموجودة في Vocabulary
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "arabic_validation.txt"
)

with open(VALIDATION_PATH, "r", encoding="utf-8") as file:
    validation_text = file.read()


unknown_characters = sorted(
    set(validation_text) - set(vocabulary)
)

# 7.1 تحليل الأحرف غير المعروفة

validation_counter = Counter(validation_text)

print("\nUnknown Characters Analysis:")
print("-" * 50)

for character in unknown_characters:

    character_name = unicodedata.name(
        character,
        "UNKNOWN UNICODE NAME"
    )

# 7.2 حساب تغطية Vocabulary

total_characters = len(validation_text)

unknown_count = sum(
    validation_counter[character]
    for character in unknown_characters
)

known_count = total_characters - unknown_count

coverage = (
    known_count / total_characters
) * 100

print("\nVocabulary Coverage:")
print(f"Total Characters: {total_characters}")
print(f"Known Characters: {known_count}")
print(f"Unknown Characters: {unknown_count}")
print(f"Coverage: {coverage:.4f}%")

character_count = validation_counter[character]

print(f"Character: {repr(character)}")
print(f"Unicode Name: {character_name}")
print(f"Frequency: {character_count}")
print("-" * 50)

print("\nUnknown Characters in Validation:")
print(unknown_characters)

print(f"Unknown Characters Count: {len(unknown_characters)}")

# 8. إنشاء دالة Encoding
def encode(input_text):
    return [stoi[character] for character in input_text]


# 9. إنشاء دالة Decoding
def decode(token_ids):
    return "".join([itos[index] for index in token_ids])


# 10. اختبار Tokenizer
# نأخذ عينة من بيانات التدريب نفسها
sample_text = text[:100]

encoded_text = encode(sample_text)

decoded_text = decode(encoded_text)


# 11. عرض النتائج
print("=" * 50)
print("ARABIC CHARACTER-LEVEL TOKENIZER")
print("=" * 50)

print(f"Vocabulary Size: {vocab_size}")

print("\nVocabulary:")
print(vocabulary)

print("\nOriginal Arabic Text:")
print(sample_text)

print("\nEncoded Text:")
print(encoded_text)

print("\nDecoded Arabic Text:")
print(decoded_text)

print("\nEncoding and Decoding Test:")
print(f"Successful: {sample_text == decoded_text}")
