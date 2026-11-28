
from pathlib import Path
from datasets import load_dataset

# 1. Project root directory
project_root = Path(__file__).resolve().parents[2]

# 2. Raw data directory
raw_dir = project_root / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

# 3. Output file
output_file = raw_dir / "arabic_text.txt"

# 4. Dataset information
dataset_name = "Jr23xd23/ArabicText-Large"
sample_size = 1000

# 5. Load dataset using streaming
print("Connecting to Arabic dataset...")

dataset = load_dataset(
    dataset_name,
    split="train",
    streaming=True
)

# 6. Download the first 1000 articles
print(f"Downloading {sample_size} Arabic articles...")

articles = []

for index, article in enumerate(dataset):
    if index >= sample_size:
        break

    title = article.get("title", "")
    content = article.get("text", "")

    if content.strip():
        articles.append(f"{title}\n{content}")

    if (index + 1) % 100 == 0:
        print(f"Processed: {index + 1}/{sample_size}")

# 7. Save articles using UTF-8
arabic_text = "\n\n".join(articles)

output_file.write_text(
    arabic_text,
    encoding="utf-8"
)

# 8. Display results
print("\n" + "=" * 50)
print("ARABIC DATASET DOWNLOAD COMPLETED")
print("=" * 50)

print(f"Articles saved: {len(articles):,}")
print(f"Characters: {len(arabic_text):,}")
print(f"File size: {output_file.stat().st_size:,} bytes")
print(f"Saved to: {output_file}")
