
# ==========================================
# Lesson 09: GPT Training
# Step 6: Best Checkpoint Saving
# ==========================================

# 1. Import Libraries
from pathlib import Path

import torch
import torch.nn as nn

from src.model.gpt import GPTLanguageModel

from src.data.batching import (
    load_datasets,
    get_batch
)

from src.tokenizer.character_tokenizer import vocab_size


# 2. Set Random Seed
torch.manual_seed(42)


# 3. Training Configuration
batch_size = 16
block_size = 8
embedding_dim = 12
num_heads = 3
num_layers = 4
dropout = 0.1

learning_rate = 0.001

max_iters = 1000
eval_interval = 100
eval_iters = 10


# 4. Checkpoint Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

checkpoint_dir = PROJECT_ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

checkpoint_path = checkpoint_dir / "gpt_best.pt"

best_val_loss = float("inf")


# 5. Select Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# 6. Load Datasets
train_data, val_data = load_datasets()

print("\nTraining Tokens:", len(train_data))
print("Validation Tokens:", len(val_data))


# 7. Create GPT Model
model = GPTLanguageModel(
    vocab_size=vocab_size,
    block_size=block_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    dropout=dropout
)

model = model.to(device)
model.train()

print("\nModel Created Successfully!")


# 8. Create Loss Function
loss_function = nn.CrossEntropyLoss()


# 9. Create Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# 10. Estimate Training and Validation Loss
@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    datasets = {
        "train": train_data,
        "validation": val_data
    }

    for split, data in datasets.items():

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(
                data,
                batch_size,
                block_size
            )

            X = X.to(device)
            Y = Y.to(device)

            logits = model(X)

            B, T, C = logits.shape

            logits_flat = logits.reshape(B * T, C)
            targets_flat = Y.reshape(B * T)

            loss = loss_function(
                logits_flat,
                targets_flat
            )

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# 11. Save Best Checkpoint
def save_checkpoint(iteration, validation_loss):

    checkpoint = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_loss": validation_loss,

        "config": {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout
        }
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    print("\nBest Checkpoint Saved!")
    print("Path:", checkpoint_path)
    print("Validation Loss:", validation_loss)


# 12. Training Loop
print("\n========== STARTING TRAINING ==========")

for iteration in range(max_iters):

    # Evaluate Model Periodically
    if iteration % eval_interval == 0:

        losses = estimate_loss()

        train_loss = losses["train"]
        validation_loss = losses["validation"]

        print(
            f"Step {iteration:4d}: "
            f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {validation_loss:.4f}"
        )

        # Check Whether This Is the Best Model
        if validation_loss < best_val_loss:

            best_val_loss = validation_loss

            save_checkpoint(
                iteration,
                best_val_loss
            )

    # Get a Training Batch
    X, Y = get_batch(
        train_data,
        batch_size,
        block_size
    )

    X = X.to(device)
    Y = Y.to(device)

    # Clear Previous Gradients
    optimizer.zero_grad()

    # Forward Pass
    logits = model(X)

    # Calculate Loss
    B, T, C = logits.shape

    logits_flat = logits.reshape(B * T, C)
    targets_flat = Y.reshape(B * T)

    loss = loss_function(
        logits_flat,
        targets_flat
    )

    # Backpropagation
    loss.backward()

    # Update Model Parameters
    optimizer.step()


# 13. Final Evaluation
final_losses = estimate_loss()

final_train_loss = final_losses["train"]
final_val_loss = final_losses["validation"]

print("\n========== FINAL EVALUATION ==========")

print("Training Loss:", final_train_loss)
print("Validation Loss:", final_val_loss)


# 14. Checkpoint Update After Final Evaluation
if final_val_loss < best_val_loss:

    best_val_loss = final_val_loss

    save_checkpoint(
        max_iters,
        best_val_loss
    )


# 15. Display Best Checkpoint
print("\n========== BEST CHECKPOINT ==========")

print("Best Validation Loss:", best_val_loss)
print("Checkpoint Path:", checkpoint_path)

print("\nGPT Training Completed Successfully!")
