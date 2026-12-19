
# ==========================================
# Lesson 16: Training GPT with BPE
# Step 1: Comparing Generated Text
# Random Sampling vs Greedy Sampling
# Character Tokenizer vs BPE Tokenizer
# ==========================================


# 1. Import Libraries

import gc
import json

from pathlib import Path

import torch

from src.model.gpt import GPTLanguageModel
from src.tokenizer.tokenizer_factory import restore_tokenizer


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

OUTPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "generated_text_comparison.json"
)


# ==========================================
# 3. Define Evaluation Settings
# ==========================================

PROMPTS = {
    "english": [
        "ROMEO:",
        "JULIET:",
        "To be, or not to be",
    ],
    "arabic": [
        "في",
    ],
}

MAX_NEW_CHARACTERS = 300

MAX_GENERATION_TOKENS = MAX_NEW_CHARACTERS * 4

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 4. Define Checkpoints to Compare
# ==========================================

CHECKPOINT_NAMES = {
    "ENG-CHAR": "eng_char_3000_best.pt",
    "ENG-BPE": "eng_bpe_3000_best.pt",
    "AR-CHAR": "arabic_char_3000_best.pt",
    "AR-BPE": "arabic_bpe_3000_best.pt",
}


# ==========================================
# 5. Load GPT Model and Tokenizer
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
        weights_only=False
    )

    # Read model configuration
    config = checkpoint["config"]

    # Restore the tokenizer saved with this checkpoint
    tokenizer = restore_tokenizer(
        checkpoint["tokenizer"]
    )

    # Validate vocabulary size
    if tokenizer.vocab_size != config["vocab_size"]:

        raise ValueError(
            f"Vocabulary mismatch in {checkpoint_name}. "
            f"Tokenizer: {tokenizer.vocab_size}, "
            f"Model: {config['vocab_size']}"
        )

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

    return model, tokenizer, checkpoint


# ==========================================
# 6. Set Random Seed
# ==========================================

def set_random_seed(seed=RANDOM_SEED):

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==========================================
# 7. Generate Text
# ==========================================

@torch.no_grad()
def generate_text(model, tokenizer, prompt, sampling_method):

    if sampling_method not in {"random", "greedy"}:

        raise ValueError(
            "Sampling method must be 'random' or 'greedy'."
        )

    # Encode initial prompt
    prompt_ids = tokenizer.encode(prompt)

    if not prompt_ids:

        raise ValueError(
            f"Prompt produced no tokens: {prompt!r}"
        )

    # Validate prompt decoding
    decoded_prompt = tokenizer.decode(prompt_ids)

    if decoded_prompt != prompt:

        raise ValueError(
            f"Prompt round-trip failed. "
            f"Original: {prompt!r}, "
            f"Decoded: {decoded_prompt!r}"
        )

    # Convert prompt tokens to a tensor
    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated_text = ""

    # Generate tokens until reaching the required character count
    for _ in range(MAX_GENERATION_TOKENS):

        # Keep only the latest context
        idx_cond = idx[:, -model.block_size:]

        # Get model predictions
        logits = model(idx_cond)

        # Select predictions for the last position
        logits = logits[:, -1, :]

        # Select the next token
        if sampling_method == "random":

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

        else:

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

        # Decode only newly generated tokens
        generated_ids = idx[0, len(prompt_ids):].tolist()

        generated_text = tokenizer.decode(
            generated_ids
        )

        # Stop after reaching the requested character count
        if len(generated_text) >= MAX_NEW_CHARACTERS:

            generated_text = generated_text[
                :MAX_NEW_CHARACTERS
            ]

            break

    else:

        raise RuntimeError(
            f"Could not generate {MAX_NEW_CHARACTERS} characters. "
            f"Generated only {len(generated_text)} characters."
        )

    # Validate generated character count
    if len(generated_text) != MAX_NEW_CHARACTERS:

        raise RuntimeError(
            f"Expected {MAX_NEW_CHARACTERS} characters, "
            f"but generated {len(generated_text)}."
        )

    return generated_text


# ==========================================
# 8. Generate Text Using Random Sampling
# ==========================================

def generate_random_text(model, tokenizer, prompt):

    # Reset random seed
    set_random_seed(RANDOM_SEED)

    return generate_text(
        model,
        tokenizer,
        prompt,
        sampling_method="random"
    )


# ==========================================
# 9. Generate Text Using Greedy Sampling
# ==========================================

def generate_greedy_text(model, tokenizer, prompt):

    return generate_text(
        model,
        tokenizer,
        prompt,
        sampling_method="greedy"
    )


# ==========================================
# 10. Compare Sampling Strategies
# ==========================================

def compare_sampling_strategies(model, tokenizer, prompt):

    results = {}

    # Random Sampling
    random_text = generate_random_text(
        model,
        tokenizer,
        prompt
    )

    results["Random Sampling"] = random_text

    print("\nSAMPLING METHOD: RANDOM")
    print("-" * 85)
    print(prompt + random_text)

    print(
        f"Generated Characters: {len(random_text)}"
    )

    # Greedy Sampling
    greedy_text = generate_greedy_text(
        model,
        tokenizer,
        prompt
    )

    results["Greedy Sampling"] = greedy_text

    print("\nSAMPLING METHOD: GREEDY")
    print("-" * 85)
    print(prompt + greedy_text)

    print(
        f"Generated Characters: {len(greedy_text)}"
    )

    return results


# ==========================================
# 11. Save Generated Texts
# ==========================================

def save_generated_texts(results):

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nGenerated Texts Saved Successfully!")
    print(f"Output Report: {OUTPUT_REPORT}")


# ==========================================
# 12. Compare Generated Text Across Models
# ==========================================

def compare_generated_text():

    print("=" * 85)
    print("GPT TEXT GENERATION COMPARISON")
    print("=" * 85)

    print(f"Device: {DEVICE}")
    print(f"Number of Models: {len(CHECKPOINT_NAMES)}")
    print(f"Maximum New Characters: {MAX_NEW_CHARACTERS}")
    print(f"Random Seed: {RANDOM_SEED}")

    print("\nSampling Strategies:")
    print("- Random Sampling")
    print("- Greedy Sampling")

    # Store all experiment results
    all_results = {}

    # Load and evaluate each model
    for model_name, checkpoint_name in CHECKPOINT_NAMES.items():

        print("\n\n" + "#" * 85)
        print(f"MODEL: {model_name}")
        print(f"CHECKPOINT: {checkpoint_name}")
        print("#" * 85)

        model, tokenizer, checkpoint = load_model(
            checkpoint_name
        )

        config = checkpoint["config"]

        language = config["language"]

        print(f"\nLanguage: {language}")
        print(f"Tokenizer: {config['tokenizer']}")
        print(f"Vocabulary Size: {config['vocab_size']}")
        print(
            f"Model Parameters: "
            f"{config['model_parameters']:,}"
        )
        print(f"Best Iteration: {checkpoint['iteration']}")
        print(
            f"Validation Loss: "
            f"{checkpoint['validation_loss']:.4f}"
        )

        # Initialize model results
        all_results[model_name] = {
            "language": language,
            "tokenizer": config["tokenizer"],
            "checkpoint": checkpoint_name,
            "best_iteration": checkpoint["iteration"],
            "validation_loss": float(
                checkpoint["validation_loss"]
            ),
            "samples": []
        }

        # Select prompts according to language
        prompts = PROMPTS[language]

        # Compare sampling strategies for every prompt
        for prompt_index, prompt in enumerate(prompts, start=1):

            print("\n" + "-" * 85)
            print(f"PROMPT {prompt_index}: {prompt}")
            print("-" * 85)

            sampling_results = compare_sampling_strategies(
                model,
                tokenizer,
                prompt
            )

            # Save each generated sample separately
            for strategy_name, generated_text in sampling_results.items():

                all_results[model_name]["samples"].append({
                    "prompt": prompt,
                    "strategy": strategy_name,
                    "generated_text": generated_text,
                    "generated_characters": len(generated_text)
                })

        # Release model resources
        del model
        del tokenizer
        del checkpoint
        del config

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # Save all generated texts
    save_generated_texts(all_results)

    print("\n" + "=" * 85)
    print("TEXT GENERATION COMPARISON COMPLETED")
    print("=" * 85)


# ==========================================
# 13. Run Evaluation
# ==========================================

if __name__ == "__main__":

    compare_generated_text()