
from pathlib import Path


# 1. تحديد المسارات
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "tiny_shakespeare.txt"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLEAN_DATA_PATH = PROCESSED_DIR / "tiny_shakespeare_clean.txt"


# 2. قراءة البيانات الأصلية
with open(RAW_DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()


# 3. فحص البيانات قبل التنظيف
print("=" * 50)
print("BEFORE CLEANING")
print("=" * 50)

print(f"Characters: {len(text):,}")
print(f"Lines: {len(text.splitlines()):,}")
print(f"Empty lines: {sum(1 for line in text.splitlines() if not line.strip()):,}")


# 4. تنظيف البيانات
cleaned_text = text.replace("\ufeff", "")
cleaned_text = cleaned_text.replace("\r\n", "\n")
cleaned_text = cleaned_text.replace("\r", "\n")


# 5. إنشاء مجلد البيانات المعالجة
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# 6. حفظ النسخة المعالجة
with open(CLEAN_DATA_PATH, "w", encoding="utf-8", newline="\n") as file:
    file.write(cleaned_text)


# 7. فحص البيانات بعد التنظيف
print("\n" + "=" * 50)
print("AFTER CLEANING")
print("=" * 50)

print(f"Characters: {len(cleaned_text):,}")
print(f"Lines: {len(cleaned_text.splitlines()):,}")
print(f"Empty lines: {sum(1 for line in cleaned_text.splitlines() if not line.strip()):,}")

print("\nCleaning completed successfully!")
print(f"Saved to: {CLEAN_DATA_PATH}")
