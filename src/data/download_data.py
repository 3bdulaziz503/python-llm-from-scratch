
from pathlib import Path
from urllib.request import urlretrieve

# 1. Dataset URL
url = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)

# 2. Project root directory
project_root = Path(__file__).resolve().parents[2]

# 3. Raw data directory
raw_dir = project_root / "data" / "raw"

# 4. Create directory if it does not exist
raw_dir.mkdir(parents=True, exist_ok=True)

# 5. Destination file
file_path = raw_dir / "tiny_shakespeare.txt"

# 6. Check whether a valid file exists
if file_path.is_file():
    print("Dataset already exists. Skipping download.")

else:
    print("Downloading Tiny Shakespeare dataset...")

    urlretrieve(url, file_path)

    print("Download completed!")

# 7. Display file information
print(f"File location: {file_path}")
print(f"File size: {file_path.stat().st_size:,} bytes")
