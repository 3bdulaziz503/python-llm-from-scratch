
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Step 3: Comparing Arabic GPT Models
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
    / "arabic_model_comparison.txt"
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
        raise ValueError(
            f"Expected Arabic checkpoint: {checkpoint_path}"
        )

    config = checkpoint["config"]

    tokenizer = CharacterTokenizer(
        "".join(checkpoint["tokenizer_vocabulary"])
    )

    # Validate Tokenizer

    assert (
        tokenizer.vocabulary
        == checkpoint["tokenizer_vocabulary"]
    )

    assert (
        tokenizer.vocab_size
        == config["vocab_size"]
    )

    assert (
        tokenizer.unk_token
        == checkpoint["unk_token"]
    )

    assert (
        tokenizer.unk_token_id
        == checkpoint["unk_token_id"]
    )

    # Rebuild GPT Model

    model = GPTLanguageModel(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    ).to(device)

    # Load Trained Weights

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, tokenizer, config


# ==========================================
# 6. Define Text Generation Function
# ==========================================

def generate_text(model, tokenizer):

    encoded_prompt = tokenizer.encode(prompt)

    context = torch.tensor(
        [encoded_prompt],
        dtype=torch.long,
        device=device
    )

    # Reset Seed Before Each Model

    torch.manual_seed(random_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    with torch.no_grad():

        generated_tokens = model.generate(
            context,
            max_new_tokens=max_new_tokens
        )

    generated_text = tokenizer.decode(
        generated_tokens[0].tolist()
    )

    return generated_text


# ==========================================
# 7. Load and Compare Models
# ==========================================

results = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 60)

    print(f"Loading {model_name} Model")

    print("=" * 60)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model, tokenizer, config = load_model(
        checkpoint_path
    )

    print("Model Loaded Successfully!")

    print(f"Block Size: {config['block_size']}")

    print(f"Vocabulary Size: {config['vocab_size']}")

    print(f"Prompt: {prompt}")

    print(f"New Tokens: {max_new_tokens}")

    generated_text = generate_text(
        model,
        tokenizer
    )

    results[model_name] = generated_text

    print("\nGenerated Arabic Text:")

    print("-" * 60)

    print(generated_text)

    print("-" * 60)


# ==========================================
# 8. Display Side-by-Side Comparison
# ==========================================

print("\n" + "=" * 60)

print("ARABIC GPT MODELS COMPARISON")

print("=" * 60)

for model_name, generated_text in results.items():

    print(f"\n{model_name}")

    print("-" * 60)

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

    file.write("ARABIC GPT MODELS COMPARISON\n")

    file.write("=" * 60 + "\n\n")

    file.write(f"Prompt: {prompt}\n")

    file.write(f"New Tokens: {max_new_tokens}\n")

    file.write(f"Random Seed: {random_seed}\n\n")

    for model_name, generated_text in results.items():

        file.write(f"\n{model_name}\n")

        file.write("-" * 60 + "\n")

        file.write(generated_text)

        file.write("\n\n")


# ==========================================
# 10. Finish
# ==========================================

print("\nComparison Completed Successfully!")

print(f"Report Saved To: {REPORT_PATH}")