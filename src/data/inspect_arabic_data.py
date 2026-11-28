
from pathlib import Path
from collections import Counter

# 1. Project root
project_root = Path(__file__).resolve().parents[2]

# 2. Dataset path
file_path = project_root / "data" / "raw" / "arabic_text.txt"

# 3. Read the Arabic dataset
text = file_path.read_text(encoding="utf-8")

# 4. Basic statistics
characters = len(text)
words = len(text.split())
lines = len(text.splitlines())
unique_characters = len(set(text))

# 5. Display statistics
print("=" * 50)
print("ARABIC DATASET INSPECTION")
print("=" * 50)

print(f"Characters: {characters:,}")
print(f"Words: {words:,}")
print(f"Lines: {lines:,}")
print(f"Unique characters: {unique_characters:,}")

# 6. Character frequency
counter = Counter(text)

print("\nTop 20 Characters:")
for character, count in counter.most_common(20):
    if character == "\n":
        label = "[NEWLINE]"
    elif character == " ":
        label = "[SPACE]"
    elif character == "\t":
        label = "[TAB]"
    else:
        label = character

    print(f"{label}: {count:,}")

# 7. Basic data quality checks
print("\nData Quality:")
print(f"Null characters: {text.count(chr(0)):,}")
print(f"Newline characters: {text.count(chr(10)):,}")
print(f"Tab characters: {text.count(chr(9)):,}")

print("\nFirst 300 characters:")
print(repr(text[:300]))
