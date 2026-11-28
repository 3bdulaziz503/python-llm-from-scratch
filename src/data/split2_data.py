
from pathlib import Path

# 1. Find project root
project_root = Path(__file__).resolve().parents[2]

# 2. Define file paths
processed_file = (
    project_root
    / "data"
    / "processed"
    / "tiny_shakespeare_clean.txt"
)

train_file = (
    project_root
    / "data"
    / "processed"
    / "train.txt"
)

validation_file = (
    project_root
    / "data"
    / "processed"
    / "validation.txt"
)

# 3. Read cleaned text
text = processed_file.read_text(encoding="utf-8")

# 4. Calculate split position
split_ratio = 0.90
split_index = int(len(text) * split_ratio)

# 5. Split the text sequentially
train_text = text[:split_index]
validation_text = text[split_index:]

# 6. Save both datasets
train_file.write_text(train_text, encoding="utf-8")
validation_file.write_text(validation_text, encoding="utf-8")

# 7. Verify the split
print("=" * 50)
print("DATASET SPLITTING")
print("=" * 50)

print(f"Total characters:      {len(text):,}")
print(f"Training characters:   {len(train_text):,}")
print(f"Validation characters: {len(validation_text):,}")

print(f"\nTraining percentage:   {len(train_text) / len(text) * 100:.2f}%")
print(f"Validation percentage: {len(validation_text) / len(text) * 100:.2f}%")

print("\nVERIFICATION")
print("=" * 50)

print(f"Training file exists:   {train_file.is_file()}")
print(f"Validation file exists: {validation_file.is_file()}")
print(f"Data preserved:         {train_text + validation_text == text}")

print("\nDATASET SPLITTING COMPLETED!")
