
from pathlib import Path


# 1. تحديد المسارات
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "tiny_shakespeare_clean.txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = OUTPUT_DIR / "train.txt"
VALIDATION_PATH = OUTPUT_DIR / "validation.txt"


# 2. قراءة البيانات
with open(INPUT_PATH, "r", encoding="utf-8") as file:
    text = file.read()


# 3. تحديد نسبة التقسيم
train_ratio = 0.90

split_index = int(len(text) * train_ratio)


# 4. تقسيم النص
train_text = text[:split_index]

validation_text = text[split_index:]


# 5. حفظ بيانات التدريب
with open(TRAIN_PATH, "w", encoding="utf-8") as file:
    file.write(train_text)


# 6. حفظ بيانات التحقق
with open(VALIDATION_PATH, "w", encoding="utf-8") as file:
    file.write(validation_text)


# 7. حساب النسب الفعلية
total_chars = len(text)

train_percentage = len(train_text) / total_chars * 100

validation_percentage = len(validation_text) / total_chars * 100


# 8. عرض النتائج
print("=" * 50)
print("DATA SPLITTING RESULTS")
print("=" * 50)

print(f"Total characters: {total_chars:,}")

print("\nTraining Data:")
print(f"Characters: {len(train_text):,}")
print(f"Percentage: {train_percentage:.2f}%")

print("\nValidation Data:")
print(f"Characters: {len(validation_text):,}")
print(f"Percentage: {validation_percentage:.2f}%")

print("\nData splitting completed successfully!")

print(f"\nTraining file: {TRAIN_PATH}")
print(f"Validation file: {VALIDATION_PATH}")
