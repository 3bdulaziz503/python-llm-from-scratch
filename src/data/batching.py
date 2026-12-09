
# ==========================================
# Lesson 09: GPT Training
# Step 1: Dataset Loading and Batching
# ==========================================

# 1. Import libraries

from pathlib import Path
import torch

# 2. Import our character tokenizer

from src.tokenizer.character_tokenizer import encode


# ==========================================
# 3. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==========================================
# 4. Load Training and Validation Data
# ==========================================

def load_datasets():

    # Define dataset paths
    train_path = PROJECT_ROOT / "data" / "processed" / "train.txt"
    validation_path = PROJECT_ROOT / "data" / "processed" / "validation.txt"

    # Read text files
    train_text = train_path.read_text(encoding="utf-8")
    validation_text = validation_path.read_text(encoding="utf-8")

    # Encode text into token IDs
    train_data = torch.tensor(
        encode(train_text),
        dtype=torch.long
    )

    val_data = torch.tensor(
        encode(validation_text),
        dtype=torch.long
    )

    return train_data, val_data


# ==========================================
# 5. Generate Batch
# ==========================================

def get_batch(data, batch_size, block_size):

    # Select random starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Generate input sequences
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    # Generate target sequences
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y
