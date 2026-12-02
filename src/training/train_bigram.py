
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import math

from pathlib import Path

from src.model.bigram import BigramLanguageModel
from src.tokenizer.character_tokenizer import encode, vocab_size


# ==========================================
# 2. TRAINING CONFIGURATION
# ==========================================

batch_size = 32
block_size = 8

max_iters = 1000
learning_rate = 0.001

eval_interval = 100
eval_iters = 10

# Early Stopping Configuration

patience = 5
best_val_loss = float('inf')
counter = 0
best_model_state = None

# ==========================================
# 3. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "data" / "processed" / "validation.txt"

# Model Checkpoint Path

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_bigram.pt"

# ==========================================
# 4. LOAD DATA
# ==========================================

with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    train_text = file.read()

with open(VALIDATION_PATH, "r", encoding="utf-8") as file:
    validation_text = file.read()


# ==========================================
# 5. ENCODE DATA INTO TENSOR
# ==========================================

train_data = torch.tensor(
    encode(train_text),
    dtype=torch.long
)

validation_data = torch.tensor(
    encode(validation_text),
    dtype=torch.long
)


# ==========================================
# 6. CREATE BATCH FUNCTION
# ==========================================

def get_batch(data):

    # اختيار مواقع عشوائية
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # مدخلات النموذج
    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    # الأهداف: الحرف التالي
    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y


# ==========================================
# 7. CREATE BIGRAM MODEL
# ==========================================

model = BigramLanguageModel(vocab_size)


# ==========================================
# 8. CREATE LOSS FUNCTION AND OPTIMIZER
# ==========================================

loss_function = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# ==========================================
# 9. MODEL EVALUATION FUNCTION
# ==========================================

@torch.no_grad()
def estimate_loss():

    out = {}

    model.eval()

    for split, data in [
        ('train', train_data),
        ('val', validation_data)
    ]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(data)

            logits = model(X)

            logits = logits.view(-1, vocab_size)
            targets = Y.view(-1)

            loss = loss_function(logits, targets)

            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()

    return out


# ==========================================
# 10. TEST BATCH AND MODEL
# ==========================================

x, y = get_batch(train_data)

print("\nBatch Information:")
print("X Shape:", x.shape)
print("Y Shape:", y.shape)

# تمرير البيانات إلى النموذج
logits = model(x)

print("\nModel Output:")
print("Logits Shape:", logits.shape)

# حساب الخسارة الأولية
initial_logits = logits.view(-1, vocab_size)
initial_targets = y.view(-1)

initial_loss = loss_function(
    initial_logits,
    initial_targets
)

print("\nInitial Loss:")
print(initial_loss.item())


# ==========================================
# 11. TRAINING LOOP WITH EARLY STOPPING
# ==========================================

print("\nStarting Training...\n")

for iteration in range(max_iters):

    # 1. Get a new Batch
    xb, yb = get_batch(train_data)

    # 2. Forward Pass
    logits = model(xb)

    # 3. Prepare data for Loss
    logits = logits.view(-1, vocab_size)
    targets = yb.view(-1)

    # 4. Calculate Loss
    loss = loss_function(logits, targets)

    # 5. Zero Gradients
    optimizer.zero_grad()

    # 6. Backpropagation
    loss.backward()

    # 7. Update Model Weights
    optimizer.step()

    # 8. Evaluate Model
    if (iteration + 1) % eval_interval == 0:

        losses = estimate_loss()

        train_loss = losses['train']
        val_loss = losses['val']

        print(
            f"Step {iteration + 1}: "
            f"Train Loss = {train_loss:.4f}, "
            f"Validation Loss = {val_loss:.4f}"
        )

        # Check for Improvement
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            counter = 0

            torch.save(
                best_model_state,
                BEST_MODEL_PATH
            )

            print("Best model saved!")

        else:

            counter += 1

            print(
                f"No improvement: "
                f"{counter}/{patience}"
            )

        # Early Stopping
        if counter >= patience:

            print("\nEarly Stopping!")

            break


# ==========================================
# 12. RESTORE BEST MODEL
# ==========================================

if best_model_state is not None:

    model.load_state_dict(best_model_state)

    print("\nBest model restored!")

    print("Best Validation Loss:", best_val_loss)


# ==========================================
# 13. TRAINING COMPLETED
# ==========================================

print("\nTraining Completed!")
print("Last Training Batch Loss:", loss.item())

# ==========================================
# 14. FINAL MODEL EVALUATION
# ==========================================

final_losses = estimate_loss()

train_loss = final_losses['train']
val_loss = final_losses['val']

train_perplexity = math.exp(train_loss)
val_perplexity = math.exp(val_loss)

print("\n" + "=" * 40)
print("FINAL MODEL EVALUATION")
print("=" * 40)

print(f"Training Loss: {train_loss:.4f}")
print(f"Validation Loss: {val_loss:.4f}")

print(f"Training Perplexity: {train_perplexity:.4f}")
print(f"Validation Perplexity: {val_perplexity:.4f}")