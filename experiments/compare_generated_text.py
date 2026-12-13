
# ==========================================
# Lesson 12: Model Evaluation
# Step 4: Comparing Sampling Strategies
# Random Sampling vs Greedy Sampling
# ==========================================

# 1. Import Libraries

from pathlib import Path

import torch

from src.model.gpt import GPTLanguageModel
from src.tokenizer.character_tokenizer import encode, decode


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


# ==========================================
# 3. Define Evaluation Settings
# ==========================================

PROMPTS = [
    "ROMEO:",
    "JULIET:",
    "To be, or not to be",
]

MAX_NEW_TOKENS = 300

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 4. Define Checkpoints to Compare
# ==========================================

CHECKPOINT_NAMES = [
    "experiment_02_lr_01_best.pt",
    "experiment_08_baseline_3000_best.pt",
]


# ==========================================
# 5. Load GPT Model
# ==========================================

def load_model(checkpoint_name):

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Load checkpoint
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    # Read model configuration
    config = checkpoint["config"]

    # Create GPT model
    model = GPTLanguageModel(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    )

    # Load trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Move model to device
    model = model.to(DEVICE)

    # Set evaluation mode
    model.eval()

    return model, checkpoint


# ==========================================
# 6. Generate Text Using Random Sampling
# ==========================================

def generate_random_text(model, prompt):

    # Encode initial prompt
    input_ids = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    # Reset random seed
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Generate text using the model's original method
    with torch.no_grad():

        generated_ids = model.generate(
            input_ids,
            max_new_tokens=MAX_NEW_TOKENS
        )

    # Decode generated tokens
    generated_text = decode(
        generated_ids[0].tolist()
    )

    return generated_text


# ==========================================
# 7. Generate Text Using Greedy Sampling
# ==========================================

def generate_greedy_text(model, prompt):

    # Encode initial prompt
    input_ids = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    # Start generation
    idx = input_ids

    with torch.no_grad():

        for _ in range(MAX_NEW_TOKENS):

            # Keep only the latest context
            idx_cond = idx[:, -model.block_size:]

            # Get model predictions
            logits = model(idx_cond)

            # Select predictions for the last position
            logits = logits[:, -1, :]

            # Select the token with the highest probability
            next_token = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

            # Append the selected token
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

    # Decode generated tokens
    generated_text = decode(
        idx[0].tolist()
    )

    return generated_text


# ==========================================
# 8. Compare Sampling Strategies
# ==========================================

def compare_sampling_strategies(model, prompt):

    # Random Sampling
    random_text = generate_random_text(
        model,
        prompt
    )

    print("\nSAMPLING METHOD: RANDOM")
    print("-" * 85)
    print(random_text)

    print(
        f"Generated Characters: "
        f"{len(random_text) - len(prompt)}"
    )

    # Greedy Sampling
    greedy_text = generate_greedy_text(
        model,
        prompt
    )

    print("\nSAMPLING METHOD: GREEDY")
    print("-" * 85)
    print(greedy_text)

    print(
        f"Generated Characters: "
        f"{len(greedy_text) - len(prompt)}"
    )


# ==========================================
# 9. Compare Generated Text Across Models
# ==========================================

def compare_generated_text():

    print("=" * 85)
    print("SAMPLING STRATEGIES EVALUATION")
    print("=" * 85)

    print(f"Device: {DEVICE}")
    print(f"Number of Prompts: {len(PROMPTS)}")
    print(f"New Characters per Prompt: {MAX_NEW_TOKENS}")
    print(f"Random Seed: {RANDOM_SEED}")

    # Load all models once
    loaded_models = []

    for checkpoint_name in CHECKPOINT_NAMES:

        model, checkpoint = load_model(
            checkpoint_name
        )

        loaded_models.append(
            (checkpoint_name, model, checkpoint)
        )

    # Compare models using each prompt
    for prompt_index, prompt in enumerate(PROMPTS, start=1):

        print("\n\n" + "=" * 85)
        print(f"PROMPT {prompt_index}: {prompt}")
        print("=" * 85)

        for checkpoint_name, model, checkpoint in loaded_models:

            print("\n" + "=" * 85)
            print(f"MODEL: {checkpoint_name}")
            print("=" * 85)

            print(
                f"Experiment: {checkpoint['experiment_name']}"
            )

            print(
                f"Best Iteration: {checkpoint['iteration']}"
            )

            print(
                f"Validation Loss: "
                f"{checkpoint['validation_loss']:.4f}"
            )

            # Compare both sampling strategies
            compare_sampling_strategies(
                model,
                prompt
            )

    # Release loaded models
    for _, model, _ in loaded_models:

        del model


# ==========================================
# 10. Run Evaluation
# ==========================================

if __name__ == "__main__":

    compare_generated_text()