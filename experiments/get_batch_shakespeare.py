
# ==========================================
# Lesson 04: Context Window
# Step 4: get_batch with Tiny Shakespeare
# ==========================================

# 1. Import libraries
from pathlib import Path
import torch

# 2. Import our character tokenizer
from src.tokenizer.character_tokenizer import encode, decode, vocab_size

# 3. Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 4. Define dataset paths
train_path = PROJECT_ROOT / "data" / "processed" / "train.txt"
validation_path = PROJECT_ROOT / "data" / "processed" / "validation.txt"

# 5. Read the datasets
train_text = train_path.read_text(encoding="utf-8")
validation_text = validation_path.read_text(encoding="utf-8")

# 6. Encode text into numbers
train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data = torch.tensor(encode(validation_text), dtype=torch.long)

# 7. Define batch parameters
batch_size = 4
block_size = 8

# 8. Set random seed
torch.manual_seed(42)


# 9. Define get_batch function
def get_batch(data, batch_size, block_size):

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y


# 10. Generate training batch
train_x, train_y = get_batch(
    train_data,
    batch_size,
    block_size
)

# 11. Generate validation batch
val_x, val_y = get_batch(
    val_data,
    batch_size,
    block_size
)

# 12. Display dataset information
print("Vocabulary size:", vocab_size)

print("\nTraining data:")
print("Number of tokens:", len(train_data))
print("Tensor shape:", train_data.shape)

print("\nValidation data:")
print("Number of tokens:", len(val_data))
print("Tensor shape:", val_data.shape)

# 13. Display training batch
print("\n========== TRAINING BATCH ==========")
print("X shape:", train_x.shape)
print("Y shape:", train_y.shape)

print("\nFirst training input:")
print(decode(train_x[0].tolist()))

print("First training target:")
print(decode(train_y[0].tolist()))

# 14. Display validation batch
print("\n========== VALIDATION BATCH ==========")
print("X shape:", val_x.shape)
print("Y shape:", val_y.shape)

print("\nFirst validation input:")
print(decode(val_x[0].tolist()))

print("First validation target:")
print(decode(val_y[0].tolist()))


# ==========================================
# Step 5: Verify Input-Target Alignment
# ==========================================

print("\n========== ALIGNMENT TEST ==========")

# Check that targets are shifted by one position
assert torch.equal(train_x[:, 1:], train_y[:, :-1])

assert torch.equal(val_x[:, 1:], val_y[:, :-1])

print("Training alignment: PASSED")
print("Validation alignment: PASSED")

print("\nAll batch tests completed successfully!")
