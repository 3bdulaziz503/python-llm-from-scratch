
from pathlib import Path

# 1. Project root
project_root = Path(__file__).resolve().parents[2]

# 2. Input and output paths
input_file = project_root / "data" / "raw" / "arabic_text.txt"

processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

output_file = processed_dir / "arabic_text_clean.txt"

# 3. Read original data
text = input_file.read_text(encoding="utf-8")

# 4. Display original statistics
original_characters = len(text)
original_lines = len(text.splitlines())

# 5. Clean line endings
clean_text = text.replace("\r\n", "\n")
clean_text = clean_text.replace("\r", "\n")

# 6. Remove UTF-8 BOM if present
clean_text = clean_text.removeprefix("\ufeff")

# 7. Remove null characters
clean_text = clean_text.replace("\x00", "")

# 8. Save cleaned data
output_file.write_text(clean_text, encoding="utf-8")

# 9. Display results
print("=" * 50)
print("ARABIC DATA CLEANING RESULTS")
print("=" * 50)

print(f"Original characters: {original_characters:,}")
print(f"Cleaned characters: {len(clean_text):,}")

print(f"Original lines: {original_lines:,}")
print(f"Cleaned lines: {len(clean_text.splitlines()):,}")

print(f"Null characters remaining: {clean_text.count(chr(0)):,}")

print(f"File saved: {output_file}")
print(f"File size: {output_file.stat().st_size:,} bytes")

print("\nData preserved:", clean_text == text)
