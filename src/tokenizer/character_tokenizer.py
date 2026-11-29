
from pathlib import Path


# 1. تحديد مسار المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "train.txt"
)


# 2. قراءة بيانات التدريب
with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    text = file.read()


# 3. إنشاء قائمة الأحرف الفريدة
vocabulary = sorted(list(set(text)))


# 4. إنشاء حجم المفردات
vocab_size = len(vocabulary)


# 5. إنشاء قاموس تحويل الأحرف إلى أرقام
stoi = {
    character: index
    for index, character in enumerate(vocabulary)
}


# 6. إنشاء قاموس تحويل الأرقام إلى أحرف
itos = {
    index: character
    for index, character in enumerate(vocabulary)
}


# 6.5. فحص الأحرف غير الموجودة في Vocabulary

VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "validation.txt"
)

with open(VALIDATION_PATH, "r", encoding="utf-8") as file:
    validation_text = file.read()

unknown_characters = sorted(
    set(validation_text) - set(vocabulary)
)

print("\nUnknown Characters in Validation:")
print(unknown_characters)

print(f"Unknown Characters Count: {len(unknown_characters)}")


# 7. إنشاء دالة Encoding
def encode(input_text):
    return [stoi[character] for character in input_text]


# 8. إنشاء دالة Decoding
def decode(token_ids):
    return "".join([itos[index] for index in token_ids])


# 9. اختبار Tokenizer
sample_text = "Hello, Shakespeare!"

encoded_text = encode(sample_text)

decoded_text = decode(encoded_text)


# 10. عرض النتائج
print("=" * 50)
print("CHARACTER-LEVEL TOKENIZER")
print("=" * 50)

print(f"Vocabulary Size: {vocab_size}")

print("\nVocabulary:")
print(vocabulary)

print("\nOriginal Text:")
print(sample_text)

print("\nEncoded Text:")
print(encoded_text)

print("\nDecoded Text:")
print(decoded_text)

print("\nEncoding and Decoding Test:")
print(f"Successful: {sample_text == decoded_text}")
