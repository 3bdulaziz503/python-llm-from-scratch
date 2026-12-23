
# Lesson 13: Training GPT on Arabic Text
# Lesson 15: Integrating BPE into GPT
# Lesson 16: Training GPT with BPE
# Lesson 17: Training Optimization
# Lesson 18: Dropout and Reproducibility
# Lesson 19: Checkpointing and Resuming GPT Training
# Step 2: Training GPT on English or Arabic Text

import argparse
import csv
import math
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
from src.training.training_optimization import (
    calculate_gradient_norm,
    clip_gradients,
)
from src.training.checkpointing import (
    save_checkpoint as save_training_checkpoint,
    load_checkpoint as load_training_checkpoint,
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
        help="Total target number of training iterations.",
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate.",
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help=(
            "Dropout probability. "
            "Must be greater than or equal to 0 and less than 1."
        ),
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

    parser.add_argument(
        "--enable-gradient-clipping",
        action="store_true",
        help="Enable global gradient norm clipping.",
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm when gradient clipping is enabled.",
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help=(
            "AdamW weight decay coefficient. "
            "Currently applied to all model parameters."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint.",
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help=(
            "Save the latest training checkpoint after this many "
            "completed optimizer updates."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 2. Validate Arguments
    # --------------------------------------------------

    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")

    if args.block_size <= 0:
        raise ValueError("Block size must be positive.")

    if args.max_iters <= 0:
        raise ValueError("Maximum iterations must be positive.")

    if args.num_merges < 0:
        raise ValueError("Number of BPE merges cannot be negative.")

    if not args.disable_scheduler and args.scheduler_t_max <= 0:
        raise ValueError("Scheduler T_max must be positive.")

    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError(
            "Dropout must be finite and between 0 (inclusive) and 1 (exclusive)."
        )

    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        raise ValueError("Maximum gradient norm must be finite and positive.")

    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("Weight decay must be finite and non-negative.")

    if args.checkpoint_interval <= 0:
        raise ValueError("Checkpoint interval must be positive.")

    # Start measuring total runtime.
    total_runtime_start = time.perf_counter()

    # --------------------------------------------------
    # 3. Reproducibility
    # --------------------------------------------------

    random_seed = 42

    train_batch_seed = 42
    eval_train_seed = 43
    eval_val_seed = 44

    torch.manual_seed(random_seed)

    # --------------------------------------------------
    # 4. Hyperparameters
    # --------------------------------------------------

    batch_size = 16

    embedding_dim = 12
    num_heads = 3
    num_layers = 4
    dropout = args.dropout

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

    best_checkpoint_path = (
        checkpoints_dir
        / f"{file_prefix}{args.name}_best.pt"
    )

    latest_checkpoint_path = (
        checkpoints_dir
        / f"{file_prefix}{args.name}_latest.pt"
    )

    # --------------------------------------------------
    # 6. Training History and Metrics
    # --------------------------------------------------

    training_history = []

    best_val_loss = float("inf")
    best_iteration = 0

    patience_counter = 0
    early_stopping_triggered = False

    training_steps = 0

    total_gradient_norm = 0.0
    max_gradient_norm = 0.0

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
    print(f"Dropout: {dropout}")
    print(f"Weight decay: {args.weight_decay}")

    print(f"Random seed: {random_seed}")
    print(f"Training batch seed: {train_batch_seed}")
    print(f"Evaluation training seed: {eval_train_seed}")
    print(f"Evaluation validation seed: {eval_val_seed}")

    print(
        "Weight decay policy: "
        "Applied to all model parameters."
    )

    print(
        f"Gradient clipping: "
        f"{'Enabled' if args.enable_gradient_clipping else 'Disabled'}"
    )

    print(f"Maximum gradient norm: {args.max_grad_norm}")

    print(
        f"Scheduler: "
        f"{'Disabled' if args.disable_scheduler else 'Enabled'}"
    )

    if not args.disable_scheduler:
        print(f"Scheduler T_max: {args.scheduler_t_max}")
        print(f"Scheduler eta_min: {eta_min}")

    print(
        f"Early stopping: "
        f"{'Enabled' if args.enable_early_stopping else 'Disabled'}"
    )

    if args.enable_early_stopping:
        print(f"Early stopping patience: {patience}")

    if args.tokenizer == "bpe":
        print(f"BPE merges: {args.num_merges}")

    print(f"Resume training: {args.resume}")
    print(f"Checkpoint interval: {args.checkpoint_interval}")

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

    # --------------------------------------------------
    # 8.1 Independent Batch Random Generators
    # --------------------------------------------------

    train_generator = torch.Generator(
        device=train_data.device
    ).manual_seed(train_batch_seed)

    eval_train_generator = torch.Generator(
        device=train_data.device
    ).manual_seed(eval_train_seed)

    eval_val_generator = torch.Generator(
        device=val_data.device
    ).manual_seed(eval_val_seed)

    generators = {
        "train": train_generator,
        "eval_train": eval_train_generator,
        "eval_val": eval_val_generator,
    }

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
        weight_decay=args.weight_decay,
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
    # 12.1 Close Training Timing Segment
    # --------------------------------------------------

    def close_training_segment():

        nonlocal training_elapsed_time
        nonlocal training_segment_start

        if training_segment_start is not None:

            synchronize_device()

            segment_end = time.perf_counter()

            training_elapsed_time += calculate_elapsed_time(
                training_segment_start,
                segment_end,
            )

            training_segment_start = None

    # --------------------------------------------------
    # 12.2 Checkpoint Configuration
    # --------------------------------------------------

    # max_iters is intentionally excluded from this configuration.
    # This allows a user to extend the total target iteration count
    # when resuming an existing experiment.

    checkpoint_config = {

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

        "weight_decay": args.weight_decay,

        "weight_decay_policy": (
            "Applied to all model parameters."
        ),

        "gradient_clipping_enabled": args.enable_gradient_clipping,

        "max_grad_norm": args.max_grad_norm,

        "scheduler_enabled": scheduler is not None,

        "scheduler_t_max": (
            args.scheduler_t_max
            if scheduler is not None
            else None
        ),

        "scheduler_eta_min": (
            eta_min
            if scheduler is not None
            else None
        ),

        "early_stopping_enabled": args.enable_early_stopping,

        "early_stopping_patience": patience,

        "eval_interval": eval_interval,

        "eval_iters": eval_iters,

        "random_seed": random_seed,

        "train_batch_seed": train_batch_seed,

        "eval_train_seed": eval_train_seed,

        "eval_val_seed": eval_val_seed,

        "model_parameters": model_parameters,

        "device": str(device),

    }

    # --------------------------------------------------
    # 12.3 Resume Training if Requested
    # --------------------------------------------------

    if args.resume:

        if not latest_checkpoint_path.exists():

            raise FileNotFoundError(
                "Cannot resume training because the latest checkpoint "
                f"does not exist: {latest_checkpoint_path}"
            )

        print("\nResuming Training")
        print("-" * 60)

        loaded_checkpoint = load_training_checkpoint(
            path=latest_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
            expected_config=checkpoint_config,
            restore_rng=True,
            generators=generators,
        )

        training_state = loaded_checkpoint["training_state"]

        required_training_state_keys = [
            "next_iteration",
            "training_steps",
            "training_history",
            "best_val_loss",
            "best_iteration",
            "patience_counter",
            "early_stopping_triggered",
            "total_gradient_norm",
            "max_gradient_norm",
            "training_elapsed_time",
        ]

        missing_training_state_keys = [
            key
            for key in required_training_state_keys
            if key not in training_state
        ]

        if missing_training_state_keys:

            raise ValueError(
                "Latest checkpoint is missing training state fields: "
                f"{missing_training_state_keys}"
            )

        training_steps = training_state["training_steps"]

        next_iteration = training_state["next_iteration"]

        if (
            not isinstance(training_steps, int)
            or isinstance(training_steps, bool)
            or training_steps < 0
        ):

            raise ValueError(
                "Checkpoint training_steps must be a non-negative integer."
            )

        if (
            not isinstance(next_iteration, int)
            or isinstance(next_iteration, bool)
            or next_iteration < 0
        ):

            raise ValueError(
                "Checkpoint next_iteration must be a non-negative integer."
            )

        if next_iteration != training_steps:

            raise ValueError(
                "Checkpoint next_iteration must match training_steps."
            )

        if training_steps > max_iters:

            raise ValueError(
                "The requested maximum iterations are smaller than "
                "the number of steps already completed."
            )

        if not isinstance(training_state["training_history"], list):

            raise ValueError(
                "Checkpoint training_history must be a list."
            )

        if training_state["early_stopping_triggered"]:

            raise ValueError(
                "This checkpoint already triggered early stopping. "
                "Start a new experiment or use a checkpoint saved "
                "before early stopping."
            )

        training_history = training_state["training_history"]

        best_val_loss = training_state["best_val_loss"]

        best_iteration = training_state["best_iteration"]

        patience_counter = training_state["patience_counter"]

        early_stopping_triggered = (
            training_state["early_stopping_triggered"]
        )

        total_gradient_norm = training_state["total_gradient_norm"]

        max_gradient_norm = training_state["max_gradient_norm"]

        training_elapsed_time = (
            training_state["training_elapsed_time"]
        )

        print(f"Latest checkpoint: {latest_checkpoint_path.name}")
        print(f"Completed training steps: {training_steps:,}")
        print(f"Remaining training steps: {max_iters - training_steps:,}")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Best iteration: {best_iteration}")

        if training_steps == max_iters:

            print(
                "The requested target has already been reached. "
                "No additional training steps are required."
            )

    # --------------------------------------------------
    # 13. Estimate Training and Validation Loss
    # --------------------------------------------------

    @torch.no_grad()
    def estimate_loss():

        model.eval()

        results = {}

        for split in ["train", "validation"]:

            losses = torch.zeros(eval_iters)

            # Each split has its own independent random generator.
            if split == "train":

                data = train_data
                generator = eval_train_generator

            else:

                data = val_data
                generator = eval_val_generator

            for k in range(eval_iters):

                x, y = get_batch(
                    data,
                    batch_size,
                    block_size,
                    generator=generator,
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

            # Calculate the mean for the current split.
            results[split] = losses.mean().item()

        model.train()

        return results

    # --------------------------------------------------
    # 14. Save Best Model Checkpoint
    # --------------------------------------------------

    def save_checkpoint(iteration, validation_loss):

        # Keep the legacy best-checkpoint format unchanged.
        # Existing text-generation scripts depend on this structure.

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

                "weight_decay": args.weight_decay,

                "weight_decay_policy": (
                    "Applied to all model parameters."
                ),

                "gradient_clipping_enabled": args.enable_gradient_clipping,

                "max_grad_norm": args.max_grad_norm,

                "scheduler_enabled": scheduler is not None,

                "scheduler_t_max": (
                    args.scheduler_t_max
                    if scheduler is not None
                    else None
                ),

                "scheduler_eta_min": (
                    eta_min
                    if scheduler is not None
                    else None
                ),

                "early_stopping_enabled": args.enable_early_stopping,

                "early_stopping_patience": patience,

                "eval_interval": eval_interval,

                "eval_iters": eval_iters,

                "max_iters": max_iters,

                "random_seed": random_seed,

                "train_batch_seed": train_batch_seed,

                "eval_train_seed": eval_train_seed,

                "eval_val_seed": eval_val_seed,

                "model_parameters": model_parameters,

            },

            "tokenizer": tokenizer_checkpoint,

        }

        torch.save(checkpoint, best_checkpoint_path)

        print(f"Best checkpoint saved: {best_checkpoint_path.name}")

    # --------------------------------------------------
    # 15. Save Latest Training Checkpoint
    # --------------------------------------------------

    def save_latest_checkpoint():

        # Close the current timing segment before saving.
        # This prevents checkpoint I/O time from being counted
        # as actual model training time.

        close_training_segment()

        training_state = {

            "next_iteration": training_steps,

            "training_steps": training_steps,

            "training_history": training_history,

            "best_val_loss": best_val_loss,

            "best_iteration": best_iteration,

            "patience_counter": patience_counter,

            "early_stopping_triggered": early_stopping_triggered,

            "total_gradient_norm": total_gradient_norm,

            "max_gradient_norm": max_gradient_norm,

            "training_elapsed_time": training_elapsed_time,

        }

        save_training_checkpoint(
            path=latest_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            training_state=training_state,
            config=checkpoint_config,
            tokenizer=tokenizer_checkpoint,
            generators=generators,
        )

        print(
            f"Latest checkpoint saved: "
            f"{latest_checkpoint_path.name} "
            f"(step {training_steps:,})"
        )

    # --------------------------------------------------
    # 16. Training Loop
    # --------------------------------------------------

    print("\nStarting Training...")
    print("=" * 60)

    model.train()

    for iteration in range(training_steps, max_iters):

        # ----------------------------------------------
        # 16.1 Close Training Segment Before Evaluation
        # ----------------------------------------------

        if iteration % eval_interval == 0:

            close_training_segment()

            # ------------------------------------------
            # 16.2 Evaluate Model
            # ------------------------------------------

            losses = estimate_loss()

            train_loss = losses["train"]
            val_loss = losses["validation"]

            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"Step {iteration:5d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.6f}"
            )

            # ------------------------------------------
            # 16.3 Record Training History
            # ------------------------------------------

            history_entry = {

                "iteration": iteration,

                "train_loss": train_loss,

                "validation_loss": val_loss,

                "learning_rate": current_lr,

            }

            # Avoid duplicate entries when resuming from a step
            # that was already evaluated in the previous run.

            if (
                training_history
                and training_history[-1]["iteration"] == iteration
            ):

                training_history[-1] = history_entry

            else:

                training_history.append(history_entry)

            # ------------------------------------------
            # 16.4 Save Best Checkpoint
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
            # 16.5 Early Stopping
            # ------------------------------------------

            if args.enable_early_stopping:

                if patience_counter >= patience:

                    print("\nEarly stopping triggered.")

                    early_stopping_triggered = True

                    # Save the latest state before leaving the loop.
                    save_latest_checkpoint()

                    break

        # ----------------------------------------------
        # 16.6 Start or Continue Training Segment
        # ----------------------------------------------

        if training_segment_start is None:

            synchronize_device()

            training_segment_start = time.perf_counter()

        # ----------------------------------------------
        # 16.7 Get Training Batch
        # ----------------------------------------------

        x, y = get_batch(
            train_data,
            batch_size,
            block_size,
            generator=train_generator,
        )

        x = x.to(device)
        y = y.to(device)

        # ----------------------------------------------
        # 16.8 Forward and Backward Pass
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

        # Measure the global gradient norm before any clipping.
        if args.enable_gradient_clipping:

            gradient_norm = clip_gradients(
                model.parameters(),
                max_norm=args.max_grad_norm,
            )

        else:

            gradient_norm = calculate_gradient_norm(
                model.parameters()
            )

        total_gradient_norm += gradient_norm
        max_gradient_norm = max(max_gradient_norm, gradient_norm)

        optimizer.step()

        # Count only completed optimizer updates.
        training_steps += 1

        # ----------------------------------------------
        # 16.9 Update Learning Rate
        # ----------------------------------------------

        if scheduler is not None:

            scheduler.step()

        # ----------------------------------------------
        # 16.10 Periodic Latest Checkpoint
        # ----------------------------------------------

        if training_steps % args.checkpoint_interval == 0:

            save_latest_checkpoint()

    # --------------------------------------------------
    # 17. Close Final Training Segment
    # --------------------------------------------------

    close_training_segment()

    # --------------------------------------------------
    # 18. Final Evaluation
    # --------------------------------------------------

    print("\nFinal Evaluation")
    print("=" * 60)

    # Always evaluate the final model, including after early stopping.
    final_losses = estimate_loss()

    final_train_loss = final_losses["train"]
    final_val_loss = final_losses["validation"]

    final_learning_rate = optimizer.param_groups[0]["lr"]

    # Avoid duplicate history entries when the final iteration
    # was already evaluated at the beginning of the training loop.
    if (
        training_history
        and training_history[-1]["iteration"] == training_steps
    ):

        training_history[-1]["train_loss"] = final_train_loss

        training_history[-1]["validation_loss"] = final_val_loss

        training_history[-1]["learning_rate"] = final_learning_rate

    else:

        training_history.append({

            "iteration": training_steps,

            "train_loss": final_train_loss,

            "validation_loss": final_val_loss,

            "learning_rate": final_learning_rate,

        })

    print(f"Final Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")

    # --------------------------------------------------
    # 19. Save Final Best Checkpoint if Necessary
    # --------------------------------------------------

    if final_val_loss < best_val_loss:

        best_val_loss = final_val_loss
        best_iteration = training_steps

        save_checkpoint(
            training_steps,
            final_val_loss,
        )

    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Iteration: {best_iteration}")

    # --------------------------------------------------
    # 20. Save Final Latest Checkpoint
    # --------------------------------------------------

    # Save the complete final state, even when the final
    # training step is not a multiple of checkpoint_interval.

    save_latest_checkpoint()

    # --------------------------------------------------
    # 21. Save Training History CSV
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
    # 22. Calculate Training Metrics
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

    mean_gradient_norm = (
        total_gradient_norm / training_steps
        if training_steps > 0
        else 0.0
    )

    print(f"Mean gradient norm: {mean_gradient_norm:.6f}")
    print(f"Maximum gradient norm: {max_gradient_norm:.6f}")

    # --------------------------------------------------
    # 23. Calculate Total Runtime
    # --------------------------------------------------

    total_runtime_seconds = calculate_elapsed_time(
        total_runtime_start,
        time.perf_counter(),
    )

    # --------------------------------------------------
    # 24. Save Training Metrics CSV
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

        "dropout": dropout,

        "weight_decay": args.weight_decay,

        "weight_decay_policy": (
            "Applied to all model parameters."
        ),

        "gradient_clipping_enabled": args.enable_gradient_clipping,

        "max_grad_norm": args.max_grad_norm,

        "mean_gradient_norm": mean_gradient_norm,

        "max_gradient_norm": max_gradient_norm,

        "scheduler_enabled": scheduler is not None,

        "scheduler_t_max": (
            args.scheduler_t_max
            if scheduler is not None
            else None
        ),

        "scheduler_eta_min": (
            eta_min
            if scheduler is not None
            else None
        ),

        "early_stopping_enabled": args.enable_early_stopping,

        "early_stopping_patience": patience,

        "early_stopping_triggered": early_stopping_triggered,

        "final_train_loss": final_train_loss,

        "final_validation_loss": final_val_loss,

        "best_validation_loss": best_val_loss,

        "best_iteration": best_iteration,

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

        "random_seed": random_seed,

        "train_batch_seed": train_batch_seed,

        "eval_train_seed": eval_train_seed,

        "eval_val_seed": eval_val_seed,

        "resumed_training": args.resume,

        "checkpoint_interval": args.checkpoint_interval,

        "total_runtime_seconds": total_runtime_seconds,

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
    # 25. Training Summary
    # --------------------------------------------------

    print("\nTraining Summary")
    print("=" * 60)

    print(f"Experiment: {args.name}")

    print(f"Training steps completed: {training_steps:,}")

    print(f"Model parameters: {model_parameters:,}")

    print(f"Dropout: {dropout}")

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

    print(f"Final validation loss: {final_val_loss:.4f}")

    print(f"Best validation loss: {best_val_loss:.4f}")

    print(f"Best iteration: {best_iteration}")

    print(f"Mean gradient norm: {mean_gradient_norm:.6f}")

    print(f"Maximum gradient norm: {max_gradient_norm:.6f}")

    print(f"Resumed training: {args.resume}")

    print(f"Latest checkpoint: {latest_checkpoint_path.name}")

    if args.enable_early_stopping:

        print(
            f"Early stopping triggered: "
            f"{early_stopping_triggered}"
        )

    print("\nGPT Training Completed Successfully!")

    print("=" * 60)


if __name__ == "__main__":

    main()