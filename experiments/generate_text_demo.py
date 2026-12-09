
# ==========================================
# Lesson 09: GPT Training
# Step 8: Text Generation
# ==========================================

# 1. Import Libraries
from pathlib import Path
import torch

from src.model.gpt import GPTLanguageModel
from src.tokenizer.character_tokenizer import encode, decode


# 2. Set Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# 3. Define Checkpoint Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

checkpoint_path = (
    PROJECT_ROOT / "checkpoints" / "gpt_best.pt"
)


# 4. Load Checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]


# 5. Create GPT Model
model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    dropout=config["dropout"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


# 6. Prepare Initial Prompt
prompt = "ROMEO:"

input_ids = torch.tensor(
    [encode(prompt)],
    dtype=torch.long,
    device=device
)


# 7. Generate New Tokens
max_new_tokens = 300

with torch.no_grad():

    generated_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens
    )


# 8. Decode Generated Tokens
generated_text = decode(
    generated_ids[0].tolist()
)


# 9. Display Results
print("\n========== GPT TEXT GENERATION ==========")

print("\nInitial Prompt:")
print(prompt)

print("\nGenerated Text:")
print(generated_text)

print("\nGenerated Characters:", max_new_tokens)

print("\nText Generation Completed Successfully!")
