
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Lesson 15: Integrating BPE into GPT
# Step 2: Loading Arabic GPT and Generating Text
# ==========================================

# 1. Import Libraries

from pathlib import Path

import torch

from src.model.gpt import GPTLanguageModel
from src.tokenizer.tokenizer_factory import restore_tokenizer


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "arabic_lesson15_arabic_bpe_smoke_best.pt"
)

# ==========================================
# 3. Select Device
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {device}")


# ==========================================
# 4. Load Checkpoint
# ==========================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

print("\nCheckpoint Loaded Successfully!")

language = checkpoint["language"]

print(f"Language: {language}")


# ==========================================
# 5. Restore Tokenizer
# ==========================================

tokenizer = restore_tokenizer(checkpoint)

tokenizer_type = checkpoint.get(
    "tokenizer_type",
    "character"
)

print("\nTokenizer Restored Successfully!")

print(f"Tokenizer Type: {tokenizer_type}")

print(f"Vocabulary Size: {tokenizer.vocab_size}")

print(f"Unknown Token: {tokenizer.unk_token}")

print(f"Unknown Token ID: {tokenizer.unk_token_id}")

if tokenizer_type == "bpe":

    print(f"BPE Merges: {len(tokenizer.merges)}")


# ==========================================
# 6. Validate Tokenizer Configuration
# ==========================================

assert tokenizer.vocab_size == checkpoint["config"]["vocab_size"]

assert tokenizer.unk_token == checkpoint["unk_token"]

assert tokenizer.unk_token_id == checkpoint["unk_token_id"]

if tokenizer_type == "bpe":

    assert len(tokenizer.merges) == checkpoint["config"]["num_merges"]

else:

    assert tokenizer.vocabulary == checkpoint["tokenizer_vocabulary"]

print("\nTokenizer Validation Passed!")


# ==========================================
# 7. Rebuild GPT Model
# ==========================================

config = checkpoint["config"]

model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    dropout=config["dropout"]
).to(device)

print("\nGPT Model Rebuilt Successfully!")


# ==========================================
# 8. Load Trained Model Weights
# ==========================================

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model Weights Loaded Successfully!")


# ==========================================
# 9. Prepare Arabic Prompt
# ==========================================

prompt = "في"

encoded_prompt = tokenizer.encode(prompt)

context = torch.tensor(
    [encoded_prompt],
    dtype=torch.long,
    device=device
)


# ==========================================
# 10. Generate Arabic Text
# ==========================================

torch.manual_seed(42)

with torch.no_grad():

    generated_tokens = model.generate(
        context,
        max_new_tokens=100
    )


# ==========================================
# 11. Decode Generated Tokens
# ==========================================

generated_text = tokenizer.decode(
    generated_tokens[0].tolist()
)


# ==========================================
# 12. Display Generated Text
# ==========================================

print("\n========== GENERATED ARABIC TEXT ==========")

print(generated_text)

print("\n===========================================")