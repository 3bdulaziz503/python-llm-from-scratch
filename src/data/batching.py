
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Lesson 15: Integrating BPE into GPT
# Lesson 18: Reproducible Batch Sampling
# Step 1: Loading English and Arabic Datasets
# ==========================================

# 1. Import libraries

from pathlib import Path
import torch

# 2. Import our tokenizer factory

from src.tokenizer.tokenizer_factory import create_tokenizer


# ==========================================
# 3. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==========================================
# 4. Load Training and Validation Data
# ==========================================

def load_datasets(
    language="english",
    tokenizer_type="character",
    num_merges=100
):

    # Define dataset paths for each language
    dataset_paths = {
        "english": {
            "train": PROJECT_ROOT / "data" / "processed" / "train.txt",
            "validation": PROJECT_ROOT / "data" / "processed" / "validation.txt"
        },
        "arabic": {
            "train": PROJECT_ROOT / "data" / "processed" / "arabic_train.txt",
            "validation": PROJECT_ROOT / "data" / "processed" / "arabic_validation.txt"
        }
    }

    # Validate the requested language
    if language not in dataset_paths:
        raise ValueError(
            f"Unsupported language: {language}. "
            "Choose 'english' or 'arabic'."
        )

    # Select dataset paths
    train_path = dataset_paths[language]["train"]
    validation_path = dataset_paths[language]["validation"]

    # Read text files
    train_text = train_path.read_text(encoding="utf-8")
    validation_text = validation_path.read_text(encoding="utf-8")

    # Create tokenizer using training text only
    tokenizer = create_tokenizer(
        training_text=train_text,
        tokenizer_type=tokenizer_type,
        num_merges=num_merges
    )

    # Encode text into token IDs
    train_data = torch.tensor(
        tokenizer.encode(train_text),
        dtype=torch.long
    )

    val_data = torch.tensor(
        tokenizer.encode(validation_text),
        dtype=torch.long
    )

    return train_data, val_data, tokenizer


# ==========================================
# 5. Generate Batch
# ==========================================

def get_batch(
    data,
    batch_size,
    block_size,
    generator=None
):

    # Select random starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,),
        generator=generator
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