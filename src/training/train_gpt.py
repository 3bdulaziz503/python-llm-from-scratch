
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Lesson 15: Integrating BPE into GPT
# Step 2: Training GPT on English or Arabic Text
# ==========================================

# 1. Import Libraries
import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn

from src.model.gpt import GPTLanguageModel
from src.data.batching import (
    load_datasets,
    get_batch
)

from src.tokenizer.tokenizer_factory import (
    tokenizer_to_checkpoint
)


# 2. Read Experiment Settings from Command Line
parser = argparse.ArgumentParser(
    description="Train GPT on English or Arabic text using Character or BPE tokenization."
)

parser.add_argument(
    "--name",
    type=str,
    default="experiment_01",
    help="Name of the experiment"
)

parser.add_argument(
    "--language",
    type=str,
    choices=["english", "arabic"],
    default="english",
    help="Language used for training"
)

parser.add_argument(
    "--tokenizer",
    type=str,
    choices=["character", "bpe"],
    default="character",
    help="Tokenizer used for training"
)

parser.add_argument(
    "--num-merges",
    type=int,
    default=100,
    help="Number of BPE merge operations"
)

parser.add_argument(
    "--block-size",
    type=int,
    default=8,
    help="Context length used by the GPT model"
)

parser.add_argument(
    "--max-iters",
    type=int,
    default=3000,
    help="Maximum number of training iterations"
)

parser.add_argument(
    "--learning-rate",
    type=float,
    default=0.001,
    help="Learning rate used for training"
)

parser.add_argument(
    "--scheduler-t-max",
    type=int,
    default=1000,
    help="T_max value used by CosineAnnealingLR"
)

parser.add_argument(
    "--disable-scheduler",
    action="store_true",
    help="Disable learning rate scheduler"
)

parser.add_argument(
    "--enable-early-stopping",
    action="store_true",
    help="Enable early stopping"
)

args = parser.parse_args()

experiment_name = args.name
language = args.language
tokenizer_type = args.tokenizer
num_merges = args.num_merges

block_size = args.block_size
max_iters = args.max_iters
learning_rate = args.learning_rate
scheduler_t_max = args.scheduler_t_max

scheduler_enabled = not args.disable_scheduler
early_stopping_enabled = args.enable_early_stopping

if learning_rate <= 0:
    parser.error("--learning-rate must be greater than zero")

if block_size <= 0:
    parser.error("--block-size must be greater than zero")

if max_iters <= 0:
    parser.error("--max-iters must be greater than zero")

if num_merges < 0:
    parser.error("--num-merges cannot be negative")

if scheduler_enabled and scheduler_t_max <= 0:
    parser.error("--scheduler-t-max must be greater than zero")


# 3. Set Random Seed
torch.manual_seed(42)


# 4. Training Configuration
batch_size = 16
embedding_dim = 12
num_heads = 3
num_layers = 4
dropout = 0.1

eval_interval = 100
eval_iters = 10

# Scheduler Configuration
eta_min = 0.0001

# Early Stopping Configuration
patience = 3


# 5. Project Paths and Experiment Files
PROJECT_ROOT = Path(__file__).resolve().parents[2]

checkpoint_dir = PROJECT_ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

reports_dir = PROJECT_ROOT / "reports"
reports_dir.mkdir(exist_ok=True)

# Keep English experiment paths unchanged
# Add an Arabic prefix to avoid overwriting English results
if language == "arabic":
    file_prefix = f"arabic_{experiment_name}"
else:
    file_prefix = experiment_name

checkpoint_path = (
    checkpoint_dir / f"{file_prefix}_best.pt"
)

csv_path = (
    reports_dir / f"{file_prefix}.csv"
)

best_val_loss = float("inf")


# 6. Training History and Early Stopping Variables
training_history = []

patience_counter = 0

early_stopping_triggered = False

last_train_loss = None
last_validation_loss = None


# 7. Display Experiment Configuration
print("\n========== EXPERIMENT CONFIGURATION ==========")

print("Experiment Name:", experiment_name)
print("Language:", language)
print("Tokenizer:", tokenizer_type)

if tokenizer_type == "bpe":
    print("Number of BPE Merges:", num_merges)

print("Learning Rate:", learning_rate)

print("Scheduler Enabled:", scheduler_enabled)

if scheduler_enabled:
    print("Scheduler:", "CosineAnnealingLR")
    print("Scheduler T_max:", scheduler_t_max)
    print("Minimum Learning Rate:", eta_min)
else:
    print("Scheduler:", "Disabled")

print("Batch Size:", batch_size)
print("Block Size:", block_size)
print("Max Iterations:", max_iters)
print("Evaluation Interval:", eval_interval)
print("Patience:", patience)
print("Early Stopping Enabled:", early_stopping_enabled)


# 8. Select Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", device)


# 9. Load Datasets
train_data, val_data, tokenizer = load_datasets(
    language=language,
    tokenizer_type=tokenizer_type,
    num_merges=num_merges
)

vocab_size = tokenizer.vocab_size

# Prepare Tokenizer Information for Checkpoints
tokenizer_checkpoint_data = tokenizer_to_checkpoint(
    tokenizer
)

print("\nTraining Tokens:", len(train_data))
print("Validation Tokens:", len(val_data))
print("Vocabulary Size:", vocab_size)
print("Unknown Token:", tokenizer.unk_token)
print("Unknown Token ID:", tokenizer.unk_token_id)


# 10. Create GPT Model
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


# 11. Create Loss Function
loss_function = nn.CrossEntropyLoss()


# 12. Create Optimizer
weight_decay = 0.0

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)


# 13. Create Learning Rate Scheduler
if scheduler_enabled:

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_t_max,
        eta_min=eta_min
    )

else:

    scheduler = None


# 14. Estimate Model Loss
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


# 15. Save Best Checkpoint
def save_checkpoint(iteration, validation_loss):

    checkpoint = {
        "experiment_name": experiment_name,
        "language": language,
        "iteration": iteration,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None
            else None
        ),

        "validation_loss": validation_loss,

        # Save Tokenizer Information
        **tokenizer_checkpoint_data,

        "config": {
            "language": language,
            "tokenizer_type": tokenizer_type,
            "num_merges": (
                num_merges
                if tokenizer_type == "bpe"
                else None
            ),

            "vocab_size": vocab_size,
            "batch_size": batch_size,
            "block_size": block_size,
            "embedding_dim": embedding_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_iters": max_iters,

            "scheduler": (
                "CosineAnnealingLR"
                if scheduler is not None
                else None
            ),

            "scheduler_enabled": scheduler_enabled,

            "scheduler_t_max": (
                scheduler_t_max
                if scheduler is not None
                else None
            ),

            "eval_interval": eval_interval,
            "eval_iters": eval_iters,
            "patience": patience,
            "early_stopping_enabled": early_stopping_enabled,

            "eta_min": (
                eta_min
                if scheduler is not None
                else None
            )
        }
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    print("\nBest Checkpoint Saved!")
    print("Path:", checkpoint_path)
    print("Validation Loss:", validation_loss)


# 16. Training Loop
print("\n========== STARTING TRAINING ==========")

for iteration in range(max_iters):

    # Evaluate Model Periodically
    if iteration % eval_interval == 0:

        losses = estimate_loss()

        train_loss = losses["train"]
        validation_loss = losses["validation"]

        # Get Current Learning Rate
        current_lr = optimizer.param_groups[0]["lr"]

        last_train_loss = train_loss
        last_validation_loss = validation_loss

        print(
            f"Step {iteration:4d}: "
            f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {validation_loss:.4f}, "
            f"Learning Rate: {current_lr:.6f}"
        )

        # Record Evaluation Results
        training_history.append({
            "iteration": iteration,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": current_lr
        })

        # Check Whether This Is the Best Model
        if validation_loss < best_val_loss:

            best_val_loss = validation_loss

            # Reset Patience Counter After Improvement
            patience_counter = 0

            save_checkpoint(
                iteration,
                best_val_loss
            )

        else:

            # No Improvement: Increase Patience Counter
            patience_counter += 1

            print(
                f"No improvement. "
                f"Patience: {patience_counter}/{patience}"
            )

        # Check Early Stopping Condition
        if early_stopping_enabled and patience_counter >= patience:

            print("\n========== EARLY STOPPING ==========")

            print(
                "Training stopped because Validation Loss "
                "did not improve."
            )

            print("Stopping Iteration:", iteration)
            print("Patience:", patience)

            early_stopping_triggered = True

            break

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

    # Update Learning Rate
    if scheduler is not None:
        scheduler.step()


# 17. Final Evaluation
print("\n========== FINAL EVALUATION ==========")

if early_stopping_triggered:

    # Reuse the Last Evaluation
    # Avoid Duplicate Evaluation Records
    final_train_loss = last_train_loss
    final_val_loss = last_validation_loss

    print("Training stopped early.")

else:

    # Evaluate After Completing All Iterations
    final_losses = estimate_loss()

    final_train_loss = final_losses["train"]
    final_val_loss = final_losses["validation"]

    print("Training completed all iterations.")

    # Record Final Evaluation
    training_history.append({
        "iteration": max_iters,
        "train_loss": final_train_loss,
        "validation_loss": final_val_loss,
        "learning_rate": optimizer.param_groups[0]["lr"]
    })


# 18. Display Final Loss Values
print("Training Loss:", final_train_loss)
print("Validation Loss:", final_val_loss)


# 19. Save Training History to CSV
fieldnames = [
    "iteration",
    "train_loss",
    "validation_loss",
    "learning_rate"
]

with open(
    csv_path,
    mode="w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(training_history)


print("\nTraining History Saved Successfully!")
print("CSV Path:", csv_path)


# 20. Checkpoint Update After Final Evaluation
if final_val_loss < best_val_loss:

    best_val_loss = final_val_loss

    save_checkpoint(
        max_iters,
        best_val_loss
    )


# 21. Display Best Checkpoint
print("\n========== BEST CHECKPOINT ==========")

print("Experiment:", experiment_name)
print("Language:", language)
print("Tokenizer:", tokenizer_type)
print("Best Validation Loss:", best_val_loss)
print("Checkpoint Path:", checkpoint_path)


# 22. Display Early Stopping Summary
print("\n========== EARLY STOPPING SUMMARY ==========")

print("Early Stopping Enabled:", early_stopping_enabled)
print("Early Stopping Triggered:", early_stopping_triggered)
print("Patience:", patience)
print("Final Patience Counter:", patience_counter)


# 23. Display Training History Summary
print("\n========== TRAINING HISTORY ==========")

print("Total Evaluation Records:", len(training_history))

for record in training_history:

    print(
        f"Step {record['iteration']:4d}: "
        f"Train Loss: {record['train_loss']:.4f}, "
        f"Validation Loss: {record['validation_loss']:.4f}, "
        f"Learning Rate: {record['learning_rate']:.6f}"
    )


print("\nGPT Training Completed Successfully!")