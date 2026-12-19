
# Lesson 13: Training GPT on Arabic Text
# Lesson 15: Integrating BPE into GPT
# Lesson 16: Training GPT with BPE
# Step 2: Training GPT on English or Arabic Text

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.model.gpt import GPTLanguageModel
from src.data.batching import load_datasets, get_batch
from src.tokenizer.tokenizer_factory import tokenizer_to_checkpoint
from src.training.training_metrics import (
    calculate_tokens_processed,
    calculate_elapsed_time,
    calculate_tokens_per_second,
    calculate_model_parameters,
)


def main():

    # --------------------------------------------------
    # 1. Parse Command-Line Arguments
    # --------------------------------------------------

    parser = argparse.ArgumentParser(
        description=(
            "Train GPT on English or Arabic text "
            "using Character or BPE tokenization."
        )
    )

    parser.add_argument(
        "--name",
        type=str,
        default="experiment_01",
        help="Experiment name.",
    )

    parser.add_argument(
        "--language",
        type=str,
        choices=["english", "arabic"],
        default="english",
        help="Dataset language.",
    )

    parser.add_argument(
        "--tokenizer",
        type=str,
        choices=["character", "bpe"],
        default="character",
        help="Tokenizer type.",
    )

    parser.add_argument(
        "--num-merges",
        type=int,
        default=100,
        help="Number of BPE merge operations.",
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=8,
        help="Context window size.",
    )

    parser.add_argument(
        "--max-iters",
        type=int,
        default=3000,
        help="Maximum training iterations.",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate.",
    )

    parser.add_argument(
        "--scheduler-t-max",
        type=int,
        default=1000,
        help="CosineAnnealingLR T_max.",
    )

    parser.add_argument(
        "--disable-scheduler",
        action="store_true",
        help="Disable learning rate scheduler.",
    )

    parser.add_argument(
        "--enable-early-stopping",
        action="store_true",
        help="Enable early stopping.",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 2. Validate Arguments
    # --------------------------------------------------

    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.block_size <= 0:
        raise ValueError("Block size must be positive.")

    if args.max_iters <= 0:
        raise ValueError("Maximum iterations must be positive.")

    if args.num_merges < 0:
        raise ValueError("Number of BPE merges cannot be negative.")

    if not args.disable_scheduler and args.scheduler_t_max <= 0:
        raise ValueError("Scheduler T_max must be positive.")

    # Start measuring total runtime.
    total_runtime_start = time.perf_counter()

    # --------------------------------------------------
    # 3. Reproducibility
    # --------------------------------------------------

    torch.manual_seed(42)

    # --------------------------------------------------
    # 4. Hyperparameters
    # --------------------------------------------------

    batch_size = 16

    embedding_dim = 12
    num_heads = 3
    num_layers = 4
    dropout = 0.1

    block_size = args.block_size
    max_iters = args.max_iters
    learning_rate = args.learning_rate

    eval_interval = 100
    eval_iters = 10

    eta_min = 0.0001
    patience = 3

    # --------------------------------------------------
    # 5. Project Paths
    # --------------------------------------------------

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    reports_dir = PROJECT_ROOT / "reports"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    file_prefix = "arabic_" if args.language == "arabic" else ""

    # --------------------------------------------------
    # 6. Training History and Metrics
    # --------------------------------------------------

    training_history = []

    best_val_loss = float("inf")
    best_iteration = 0

    patience_counter = 0
    early_stopping_triggered = False

    last_train_loss = None
    last_val_loss = None

    training_steps = 0

    training_elapsed_time = 0.0
    training_segment_start = None

    # --------------------------------------------------
    # 7. Device Configuration
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("GPT TRAINING")
    print("=" * 60)

    print(f"Experiment: {args.name}")
    print(f"Language: {args.language}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Device: {device}")

    print(f"Block size: {block_size}")
    print(f"Maximum iterations: {max_iters}")
    print(f"Learning rate: {learning_rate}")

    print(
        f"Scheduler: "
        f"{'Disabled' if args.disable_scheduler else 'Enabled'}"
    )

    print(
        f"Early stopping: "
        f"{'Enabled' if args.enable_early_stopping else 'Disabled'}"
    )

    if args.tokenizer == "bpe":
        print(f"BPE merges: {args.num_merges}")

    print("=" * 60)

    # --------------------------------------------------
    # 8. Load Dataset and Tokenizer
    # --------------------------------------------------

    train_data, val_data, tokenizer = load_datasets(
        language=args.language,
        tokenizer_type=args.tokenizer,
        num_merges=args.num_merges,
    )

    vocab_size = tokenizer.vocab_size

    tokenizer_checkpoint = tokenizer_to_checkpoint(tokenizer)

    print("\nDataset Information")
    print("-" * 60)

    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")
    print(f"Vocabulary size: {vocab_size:,}")

    # --------------------------------------------------
    # 9. Create GPT Model
    # --------------------------------------------------

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        block_size=block_size,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    )

    model = model.to(device)

    model_parameters = calculate_model_parameters(model)

    print("\nModel Information")
    print("-" * 60)

    print(f"Model parameters: {model_parameters:,}")

    # --------------------------------------------------
    # 10. Loss Function and Optimizer
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    loss_function = nn.CrossEntropyLoss()

    # --------------------------------------------------
    # 11. Learning Rate Scheduler
    # --------------------------------------------------

    scheduler = None

    if not args.disable_scheduler:

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.scheduler_t_max,
            eta_min=eta_min,
        )

    # --------------------------------------------------
    # 12. Device Synchronization
    # --------------------------------------------------

    def synchronize_device():

        # CUDA operations are asynchronous.
        # Synchronization ensures completed GPU operations
        # are included in timing measurements.

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # --------------------------------------------------
    # 13. Estimate Training and Validation Loss
    # --------------------------------------------------

    @torch.no_grad()
    def estimate_loss():

        model.eval()

        results = {}

        for split in ["train", "validation"]:

            losses = torch.zeros(eval_iters)

            for k in range(eval_iters):

                if split == "train":

                    x, y = get_batch(
                        train_data,
                        batch_size,
                        block_size,
                    )

                else:

                    x, y = get_batch(
                        val_data,
                        batch_size,
                        block_size,
                    )

                x = x.to(device)
                y = y.to(device)

                # Forward pass: the model returns logits only.
                logits = model(x)

                # Flatten logits and targets for CrossEntropyLoss.
                B, T, C = logits.shape

                loss = loss_function(
                    logits.reshape(B * T, C),
                    y.reshape(B * T),
                )

                losses[k] = loss.item()

            results[split] = losses.mean().item()

        model.train()

        return results

    # --------------------------------------------------
    # 14. Save Model Checkpoint
    # --------------------------------------------------

    def save_checkpoint(iteration, validation_loss):

        checkpoint_path = (
            checkpoints_dir
            / f"{file_prefix}{args.name}_best.pt"
        )

        checkpoint = {

            "iteration": iteration,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),

            "validation_loss": validation_loss,

            "config": {

                "language": args.language,

                "tokenizer": args.tokenizer,

                "num_merges": args.num_merges,

                "vocab_size": vocab_size,

                "block_size": block_size,

                "batch_size": batch_size,

                "embedding_dim": embedding_dim,

                "num_heads": num_heads,

                "num_layers": num_layers,

                "dropout": dropout,

                "learning_rate": learning_rate,

                "max_iters": max_iters,

                "model_parameters": model_parameters,

            },

            "tokenizer": tokenizer_checkpoint,

        }

        torch.save(checkpoint, checkpoint_path)

        print(f"Checkpoint saved: {checkpoint_path.name}")

    # --------------------------------------------------
    # 15. Training Loop
    # --------------------------------------------------

    print("\nStarting Training...")
    print("=" * 60)

    for iteration in range(max_iters):

        # ----------------------------------------------
        # 15.1 Close Training Segment Before Evaluation
        # ----------------------------------------------

        if iteration % eval_interval == 0:

            if training_segment_start is not None:

                synchronize_device()

                segment_end = time.perf_counter()

                training_elapsed_time += calculate_elapsed_time(
                    training_segment_start,
                    segment_end,
                )

                training_segment_start = None

            # ------------------------------------------
            # 15.2 Evaluate Model
            # ------------------------------------------

            losses = estimate_loss()

            train_loss = losses["train"]
            val_loss = losses["validation"]

            last_train_loss = train_loss
            last_val_loss = val_loss

            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"Step {iteration:5d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            # ------------------------------------------
            # 15.3 Record Training History
            # ------------------------------------------

            training_history.append({

                "iteration": iteration,

                "train_loss": train_loss,

                "validation_loss": val_loss,

                "learning_rate": current_lr,

            })

            # ------------------------------------------
            # 15.4 Save Best Checkpoint
            # ------------------------------------------

            if val_loss < best_val_loss:

                best_val_loss = val_loss
                best_iteration = iteration

                patience_counter = 0

                save_checkpoint(
                    iteration,
                    val_loss,
                )

            else:

                patience_counter += 1

            # ------------------------------------------
            # 15.5 Early Stopping
            # ------------------------------------------

            if args.enable_early_stopping:

                if patience_counter >= patience:

                    print("\nEarly stopping triggered.")

                    early_stopping_triggered = True

                    break

        # ----------------------------------------------
        # 15.6 Start or Continue Training Segment
        # ----------------------------------------------

        if training_segment_start is None:

            synchronize_device()

            training_segment_start = time.perf_counter()

        # ----------------------------------------------
        # 15.7 Get Training Batch
        # ----------------------------------------------

        x, y = get_batch(
            train_data,
            batch_size,
            block_size,
        )

        x = x.to(device)
        y = y.to(device)

        # ----------------------------------------------
        # 15.8 Forward and Backward Pass
        # ----------------------------------------------

        optimizer.zero_grad(set_to_none=True)

        # The model returns logits only.
        logits = model(x)

        # Calculate loss outside the model.
        B, T, C = logits.shape

        loss = loss_function(
            logits.reshape(B * T, C),
            y.reshape(B * T),
        )

        loss.backward()

        optimizer.step()

        # Count only completed optimizer updates.
        training_steps += 1

        # ----------------------------------------------
        # 15.9 Update Learning Rate
        # ----------------------------------------------

        if scheduler is not None:

            scheduler.step()

    # --------------------------------------------------
    # 16. Close Final Training Segment
    # --------------------------------------------------

    if training_segment_start is not None:

        synchronize_device()

        segment_end = time.perf_counter()

        training_elapsed_time += calculate_elapsed_time(
            training_segment_start,
            segment_end,
        )

        training_segment_start = None

    # --------------------------------------------------
    # 17. Final Evaluation
    # --------------------------------------------------

    print("\nFinal Evaluation")
    print("=" * 60)

    if early_stopping_triggered:

        final_train_loss = last_train_loss
        final_val_loss = last_val_loss

    else:

        final_losses = estimate_loss()

        final_train_loss = final_losses["train"]
        final_val_loss = final_losses["validation"]

        training_history.append({

            "iteration": training_steps,

            "train_loss": final_train_loss,

            "validation_loss": final_val_loss,

            "learning_rate": optimizer.param_groups[0]["lr"],

        })

    print(f"Final Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")

    # --------------------------------------------------
    # 18. Save Final Best Checkpoint if Necessary
    # --------------------------------------------------

    if final_val_loss < best_val_loss:

        best_val_loss = final_val_loss
        best_iteration = training_steps

        save_checkpoint(
            training_steps,
            final_val_loss,
        )

    # --------------------------------------------------
    # 19. Save Training History CSV
    # --------------------------------------------------

    history_csv_path = (
        reports_dir
        / f"{file_prefix}{args.name}_history.csv"
    )

    with open(
        history_csv_path,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        fieldnames = [
            "iteration",
            "train_loss",
            "validation_loss",
            "learning_rate",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(training_history)

    print(f"\nTraining history saved: {history_csv_path.name}")

    # --------------------------------------------------
    # 20. Calculate Training Metrics
    # --------------------------------------------------

    total_input_tokens = calculate_tokens_processed(
        batch_size=batch_size,
        block_size=block_size,
        training_steps=training_steps,
    )

    if training_elapsed_time > 0:

        tokens_per_second = calculate_tokens_per_second(
            total_tokens=total_input_tokens,
            training_time=training_elapsed_time,
        )

    else:

        tokens_per_second = 0.0

    # --------------------------------------------------
    # 21. Calculate Total Runtime
    # --------------------------------------------------

    total_runtime_seconds = calculate_elapsed_time(
        total_runtime_start,
        time.perf_counter(),
    )

    # --------------------------------------------------
    # 22. Save Training Metrics CSV
    # --------------------------------------------------

    metrics_csv_path = (
        reports_dir
        / f"{file_prefix}{args.name}_metrics.csv"
    )

    metrics = {

        "experiment_name": args.name,

        "language": args.language,

        "tokenizer": args.tokenizer,

        "device": str(device),

        "batch_size": batch_size,

        "block_size": block_size,

        "max_iters": max_iters,

        "learning_rate": learning_rate,

        "num_merges": (
            args.num_merges
            if args.tokenizer == "bpe"
            else 0
        ),

        "training_steps": training_steps,

        "total_input_tokens": total_input_tokens,

        "training_time_seconds": training_elapsed_time,

        "tokens_per_second": tokens_per_second,

        "model_parameters": model_parameters,

        "total_runtime_seconds": total_runtime_seconds,

        "early_stopping_triggered": early_stopping_triggered,

    }

    with open(
        metrics_csv_path,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=metrics.keys(),
        )

        writer.writeheader()

        writer.writerow(metrics)

    print(f"Training metrics saved: {metrics_csv_path.name}")

    # --------------------------------------------------
    # 23. Training Summary
    # --------------------------------------------------

    print("\nTraining Summary")
    print("=" * 60)

    print(f"Experiment: {args.name}")

    print(f"Training steps completed: {training_steps:,}")

    print(f"Model parameters: {model_parameters:,}")

    print(f"Total input tokens: {total_input_tokens:,}")

    print(
        f"Training time: "
        f"{training_elapsed_time:.2f} seconds"
    )

    print(
        f"Training throughput: "
        f"{tokens_per_second:.2f} tokens/second"
    )

    print(
        f"Total runtime: "
        f"{total_runtime_seconds:.2f} seconds"
    )

    print(f"Best validation loss: {best_val_loss:.4f}")

    print(f"Best iteration: {best_iteration}")

    if args.enable_early_stopping:

        print(
            f"Early stopping triggered: "
            f"{early_stopping_triggered}"
        )

    print("\nGPT Training Completed Successfully!")

    print("=" * 60)


if __name__ == "__main__":

    main()