
from pathlib import Path

# 1. Project root
project_root = Path(__file__).resolve().parents[2]

# 2. Input file
input_file = (
    project_root
    / "data"
    / "processed"
    / "arabic_text_clean.txt"
)

# 3. Output directory
output_dir = project_root / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

# 4. Read cleaned data
text = input_file.read_text(encoding="utf-8")

# 5. Calculate split position
split_ratio = 0.90
split_index = int(len(text) * split_ratio)

# 6. Split data
train_text = text[:split_index]
validation_text = text[split_index:]

# 7. Save training data
train_file = output_dir / "arabic_train.txt"
train_file.write_text(train_text, encoding="utf-8")

# 8. Save validation data
validation_file = output_dir / "arabic_validation.txt"
validation_file.write_text(validation_text, encoding="utf-8")

# 9. Display results
print("=" * 50)
print("ARABIC DATASET SPLIT RESULTS")
print("=" * 50)

print(f"Total characters: {len(text):,}")

print(
    f"Training characters: {len(train_text):,} "
    f"({len(train_text) / len(text) * 100:.1f}%)"
)

print(
    f"Validation characters: {len(validation_text):,} "
    f"({len(validation_text) / len(text) * 100:.1f}%)"
)

print("\nFiles:")
print(f"Training: {train_file}")
print(f"Validation: {validation_file}")

# 10. Verify data preservation
combined_text = train_text + validation_text

print("\nData Verification:")
print(f"Data preserved: {combined_text == text}")
print(f"Training file exists: {train_file.is_file()}")
print(f"Validation file exists: {validation_file.is_file()}")
