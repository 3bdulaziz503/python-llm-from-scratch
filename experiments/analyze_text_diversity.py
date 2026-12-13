
# ==========================================
# Lesson 12: Model Evaluation
# Step 6: Analyzing Text Diversity
# Character Diversity and Trigram Repetition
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

TEMPERATURES = [
    0.5,
    1.0,
    1.5,
]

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
# 6. Generate Text Using Temperature Sampling
# ==========================================

def generate_temperature_text(model, prompt, temperature):

    if temperature <= 0:

        raise ValueError(
            "Temperature must be greater than zero."
        )

    # Encode initial prompt
    input_ids = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    # Start generation
    idx = input_ids

    # Reset random seed
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(RANDOM_SEED)

    with torch.no_grad():

        for _ in range(MAX_NEW_TOKENS):

            # Keep only the latest context
            idx_cond = idx[:, -model.block_size:]

            # Get model predictions
            logits = model(idx_cond)

            # Select predictions for the last position
            logits = logits[:, -1, :]

            # Apply temperature
            scaled_logits = logits / temperature

            # Convert logits into probabilities
            probabilities = torch.softmax(
                scaled_logits,
                dim=-1
            )

            # Select the next token randomly
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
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

    # Return only newly generated characters
    new_text = generated_text[len(prompt):]

    return new_text


# ==========================================
# 7. Calculate Unique Character Ratio
# ==========================================

def calculate_unique_character_ratio(text):

    if len(text) == 0:

        return 0.0

    # Find unique characters
    unique_characters = set(text)

    # Calculate ratio
    ratio = len(unique_characters) / len(text)

    return ratio


# ==========================================
# 8. Extract Character Trigrams
# ==========================================

def get_trigrams(text):

    trigrams = []

    # Extract overlapping groups of three characters
    for i in range(len(text) - 2):

        trigram = text[i:i + 3]

        trigrams.append(trigram)

    return trigrams


# ==========================================
# 9. Calculate Trigram Diversity Metrics
# ==========================================

def calculate_trigram_metrics(text):

    trigrams = get_trigrams(text)

    # Handle text shorter than three characters
    if len(trigrams) == 0:

        return 0.0, 0.0

    # Find unique trigrams
    unique_trigrams = set(trigrams)

    # Count all trigrams
    total_trigrams = len(trigrams)

    # Count unique trigrams
    total_unique_trigrams = len(unique_trigrams)

    # Calculate unique trigram ratio
    unique_ratio = (
        total_unique_trigrams / total_trigrams
    )

    # Calculate repeated trigram ratio
    repeated_ratio = (
        total_trigrams - total_unique_trigrams
    ) / total_trigrams

    return unique_ratio, repeated_ratio


# ==========================================
# 10. Analyze Generated Text
# ==========================================

def analyze_generated_text(text):

    unique_character_ratio = (
        calculate_unique_character_ratio(text)
    )

    unique_trigram_ratio, repeated_trigram_ratio = (
        calculate_trigram_metrics(text)
    )

    return {
        "unique_character_ratio": unique_character_ratio,
        "unique_trigram_ratio": unique_trigram_ratio,
        "repeated_trigram_ratio": repeated_trigram_ratio,
    }


# ==========================================
# 11. Print Evaluation Results
# ==========================================

def print_results(
    model_name,
    prompt,
    temperature,
    metrics
):

    print(
        f"{model_name:<38}"
        f"{prompt[:18]:<20}"
        f"{temperature:<12.1f}"
        f"{metrics['unique_character_ratio']:<18.2%}"
        f"{metrics['unique_trigram_ratio']:<18.2%}"
        f"{metrics['repeated_trigram_ratio']:<18.2%}"
    )


# ==========================================
# 12. Run Text Diversity Evaluation
# ==========================================

def analyze_text_diversity():

    print("=" * 125)
    print("TEXT DIVERSITY EVALUATION")
    print("=" * 125)

    print(f"Device: {DEVICE}")
    print(f"Number of Prompts: {len(PROMPTS)}")
    print(f"New Characters per Prompt: {MAX_NEW_TOKENS}")
    print(f"Temperatures: {TEMPERATURES}")
    print(f"Random Seed: {RANDOM_SEED}")

    # Print table header
    print("\n" + "=" * 125)

    print(
        f"{'MODEL':<38}"
        f"{'PROMPT':<20}"
        f"{'TEMP':<12}"
        f"{'UNIQUE CHAR':<18}"
        f"{'UNIQUE TRIGRAM':<18}"
        f"{'REPEATED TRIGRAM':<18}"
    )

    print("-" * 125)

    # Load all models once
    loaded_models = []

    for checkpoint_name in CHECKPOINT_NAMES:

        model, checkpoint = load_model(
            checkpoint_name
        )

        loaded_models.append(
            (checkpoint_name, model, checkpoint)
        )

    # Analyze each prompt and model
    for prompt in PROMPTS:

        for checkpoint_name, model, checkpoint in loaded_models:

            for temperature in TEMPERATURES:

                # Generate new text
                generated_text = generate_temperature_text(
                    model,
                    prompt,
                    temperature
                )

                # Calculate metrics
                metrics = analyze_generated_text(
                    generated_text
                )

                # Print results
                print_results(
                    checkpoint_name,
                    prompt,
                    temperature,
                    metrics
                )

    # Release loaded models
    for _, model, _ in loaded_models:

        del model

    print("\n" + "=" * 125)
    print("TEXT DIVERSITY EVALUATION COMPLETED")
    print("=" * 125)


# ==========================================
# 13. Run Evaluation
# ==========================================

if __name__ == "__main__":

    analyze_text_diversity()