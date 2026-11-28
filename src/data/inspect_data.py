from collections import Counter

from pathlib import Path

# 1. Locate project directory
project_root = Path(__file__).resolve().parents[2]

# 2. Locate dataset
file_path = project_root / "data" / "raw" / "tiny_shakespeare.txt"

# 3. Read text
text = file_path.read_text(encoding="utf-8")

# ==========================================
# TEXT CLEANING INSPECTION
# ==========================================

print("\nTEXT CLEANING INSPECTION")
print("=" * 50)

# 1. Check line endings
print(f"Windows line endings (\\r\\n): {text.count(chr(13) + chr(10)):,}")
print(f"Unix line endings (\\n):       {text.count(chr(10)):,}")

# 2. Check special characters
print(f"Carriage returns (\\r): {text.count(chr(13)):,}")
print(f"Tab characters (\\t):   {text.count(chr(9)):,}")
print(f"Null characters (\\0):  {text.count(chr(0)):,}")

# 3. Check leading and trailing whitespace
print(f"Starts with whitespace: {text[0].isspace()}")
print(f"Ends with whitespace:   {text[-1].isspace()}")

# 4. Show the beginning and end of the dataset
print("\nFIRST 100 CHARACTERS:")
print(repr(text[:100]))

print("\nLAST 100 CHARACTERS:")
print(repr(text[-100:]))

# 4. Basic statistics
num_characters = len(text)
num_words = len(text.split())
num_lines = len(text.splitlines())

# 5. Display statistics
print("=" * 50)
print("TINY SHAKESPEARE DATASET")
print("=" * 50)

print(f"Characters: {num_characters:,}")
print(f"Words:      {num_words:,}")
print(f"Lines:      {num_lines:,}")

# 6. Display a sample
print("\nFIRST 500 CHARACTERS")
print("=" * 50)
print(text[:500])


# 7. Character analysis
char_counts = Counter(text)

unique_characters = len(char_counts)

print("\nCHARACTER ANALYSIS")
print("=" * 50)

print(f"Unique characters: {unique_characters}")
print(f"Whitespace characters: {sum(c.isspace() for c in text):,}")
print(f"Newline characters: {text.count(chr(10)):,}")

# 8. Most frequent characters
print("\nTOP 20 MOST FREQUENT CHARACTERS")
print("=" * 50)

for character, count in char_counts.most_common(20):
    print(f"{repr(character):10} : {count:,}")


# import matplotlib.pyplot as plt

# # Get the 20 most frequent characters
# top_chars = char_counts.most_common(20)

# characters = [repr(char) for char, count in top_chars]
# frequencies = [count for char, count in top_chars]

# # Create bar chart
# plt.figure(figsize=(12, 6))

# plt.bar(characters, frequencies)

# plt.title("Top 20 Most Frequent Characters")
# plt.xlabel("Characters")
# plt.ylabel("Frequency")

# plt.xticks(rotation=45)
# plt.tight_layout()

# plt.show()


import matplotlib.pyplot as plt
from pathlib import Path

# Get the 20 most frequent characters
top_chars = char_counts.most_common(20)

characters = [repr(char) for char, count in top_chars]
frequencies = [count for char, count in top_chars]

# Create reports directory
reports_dir = project_root / "docs" / "reports" / "lesson-02"
reports_dir.mkdir(parents=True, exist_ok=True)

# Create bar chart
plt.figure(figsize=(12, 6))

plt.bar(characters, frequencies)

plt.title("Top 20 Most Frequent Characters")
plt.xlabel("Characters")
plt.ylabel("Frequency")

plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
chart_path = reports_dir / "top-20-characters.png"

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

print(f"Chart saved successfully: {chart_path}")

# Display chart
plt.show()

