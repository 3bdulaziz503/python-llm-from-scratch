
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Step 5: Comparing Sampling Strategies
# ==========================================


# 1. Import Libraries

from pathlib import Path

import torch

from src.model.gpt import GPTLanguageModel
from src.tokenizer.tokenizer import CharacterTokenizer


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = {
    "Block 8": (
        PROJECT_ROOT
        / "checkpoints"
        / "arabic_arabic_baseline_best.pt"
    ),
    "Block 32": (
        PROJECT_ROOT
        / "checkpoints"
        / "arabic_arabic_block32_best.pt"
    )
}

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "arabic_sampling_comparison.txt"
)


# ==========================================
# 3. Select Device
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {device}")


# ==========================================
# 4. Define Generation Settings
# ==========================================

prompt = "في"

max_new_tokens = 300

random_seed = 42

temperature = 0.8

top_k = 40


# ==========================================
# 5. Define Model Loading Function
# ==========================================

def load_model(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if checkpoint["language"] != "arabic":
        raise ValueError("Expected an Arabic checkpoint.")

    config = checkpoint["config"]

    tokenizer = CharacterTokenizer(
        "".join(checkpoint["tokenizer_vocabulary"])
    )

    assert tokenizer.vocabulary == checkpoint["tokenizer_vocabulary"]
    assert tokenizer.vocab_size == config["vocab_size"]
    assert tokenizer.unk_token == checkpoint["unk_token"]
    assert tokenizer.unk_token_id == checkpoint["unk_token_id"]

    model = GPTLanguageModel(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, tokenizer, config


# ==========================================
# 6. Define Text Generation Function
# ==========================================

def generate_text(
    model,
    tokenizer,
    strategy,
    temperature=1.0,
    top_k=40
):

    encoded_prompt = tokenizer.encode(prompt)

    idx = torch.tensor(
        [encoded_prompt],
        dtype=torch.long,
        device=device
    )

    torch.manual_seed(random_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the available context

            idx_cond = idx[:, -model.block_size:]

            # Get Model Predictions

            logits = model(idx_cond)

            # Get Predictions for the Last Position

            logits = logits[:, -1, :]

            # Select the Next Token

            if strategy == "greedy":

                next_token = torch.argmax(
                    logits,
                    dim=-1,
                    keepdim=True
                )

            elif strategy == "random":

                probabilities = torch.softmax(
                    logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

            elif strategy == "temperature":

                probabilities = torch.softmax(
                    logits / temperature,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

            elif strategy == "top_k":

                # Keep the top-k highest logits

                k = min(top_k, logits.size(-1))

                top_k_values, _ = torch.topk(
                    logits,
                    k
                )

                # Get the lowest value among the top-k

                threshold = top_k_values[:, -1].unsqueeze(-1)

                # Remove all logits outside the top-k

                filtered_logits = logits.masked_fill(
                    logits < threshold,
                    float("-inf")
                )

                # Convert the remaining logits into probabilities

                probabilities = torch.softmax(
                    filtered_logits,
                    dim=-1
                )

                # Sample from the top-k tokens

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

            else:
                raise ValueError(
                    f"Unknown strategy: {strategy}"
                )

            # Append the New Token

            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

    return tokenizer.decode(
        idx[0].tolist()
    )


# ==========================================
# 7. Define Sampling Strategies
# ==========================================

strategies = {
    "Random Sampling": {
        "strategy": "random"
    },
    "Temperature Sampling (0.8)": {
        "strategy": "temperature",
        "temperature": temperature
    },
    "Greedy Sampling": {
        "strategy": "greedy"
    },
    "Top-k Sampling (40)": {
        "strategy": "top_k",
        "top_k": top_k
    }
}


# ==========================================
# 8. Run Experiments
# ==========================================

results = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 70)

    print(f"MODEL: {model_name}")

    print("=" * 70)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model, tokenizer, config = load_model(
        checkpoint_path
    )

    print(f"Block Size: {config['block_size']}")

    print(f"Vocabulary Size: {config['vocab_size']}")

    results[model_name] = {}

    for strategy_name, settings in strategies.items():

        print("\n" + "-" * 70)

        print(f"Strategy: {strategy_name}")

        print("-" * 70)

        generated_text = generate_text(
            model=model,
            tokenizer=tokenizer,
            **settings
        )

        results[model_name][strategy_name] = generated_text

        print(generated_text)


# ==========================================
# 9. Save Comparison Results
# ==========================================

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("ARABIC SAMPLING STRATEGIES COMPARISON\n")

    file.write("=" * 70 + "\n")

    file.write(f"Prompt: {prompt}\n")
    file.write(f"New Tokens: {max_new_tokens}\n")
    file.write(f"Random Seed: {random_seed}\n")
    file.write(f"Temperature: {temperature}\n")
    file.write(f"Top-k: {top_k}\n")

    for model_name, model_results in results.items():

        file.write(f"\n\nMODEL: {model_name}\n")

        file.write("=" * 70 + "\n")

        for strategy_name, generated_text in model_results.items():

            file.write(f"\n{strategy_name}\n")

            file.write("-" * 70 + "\n")

            file.write(generated_text)

            file.write("\n")


# ==========================================
# 10. Finish
# ==========================================

print("\nComparison Completed Successfully!")

print(f"Report Saved To: {REPORT_PATH}")