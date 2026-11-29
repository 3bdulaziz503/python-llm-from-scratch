
from pathlib import Path

# 1. Find the project root directory
project_root = Path(__file__).resolve().parents[2]

# 2. Define input and output files
raw_file = project_root / "data" / "raw" / "tiny_shakespeare.txt"
processed_dir = project_root / "data" / "processed"
processed_file = processed_dir / "tiny_shakespeare_clean.txt"

# 3. Create processed directory if needed
processed_dir.mkdir(parents=True, exist_ok=True)

# 4. Read the original dataset
text = raw_file.read_text(encoding="utf-8")

# 5. Clean the text
clean_text = text

# Normalize line endings
clean_text = clean_text.replace("\r\n", "\n")
clean_text = clean_text.replace("\r", "\n")

# Remove UTF-8 BOM if present
clean_text = clean_text.replace("\ufeff", "")

# Remove null characters if present
clean_text = clean_text.replace("\x00", "")

# 6. Save the cleaned dataset
processed_file.write_text(clean_text, encoding="utf-8")

# 7. Verify the result
print("=" * 50)
print("TEXT CLEANING COMPLETED")
print("=" * 50)

print(f"Original characters: {len(text):,}")
print(f"Cleaned characters:  {len(clean_text):,}")
print(f"Original file size:  {raw_file.stat().st_size:,} bytes")
print(f"Cleaned file size:   {processed_file.stat().st_size:,} bytes")

print(f"\nOutput file: {processed_file}")
print(f"Original unchanged: {raw_file.read_text(encoding='utf-8') == text}")
print(f"Files identical:    {text == clean_text}")
