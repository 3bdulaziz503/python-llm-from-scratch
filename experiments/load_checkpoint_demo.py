
# ==========================================
# Lesson 09: GPT Training
# Step 7: Loading Best Checkpoint
# ==========================================

# 1. Import Libraries
from pathlib import Path
import torch

from src.model.gpt import GPTLanguageModel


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

print("\nCheckpoint Loaded Successfully!")


# 5. Read Model Configuration
config = checkpoint["config"]

print("\n========== MODEL CONFIGURATION ==========")

for key, value in config.items():
    print(f"{key}: {value}")


# 6. Create New GPT Model
model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    num_layers=config["num_layers"],
    dropout=config["dropout"]
)


# 7. Restore Model Weights
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)


# 8. Set Evaluation Mode
model.eval()


# 9. Display Checkpoint Information
print("\n========== CHECKPOINT INFORMATION ==========")

print("Training Iteration:", checkpoint["iteration"])

print("Validation Loss:", checkpoint["validation_loss"])

print("Model Loaded Successfully!")


# 10. Count Model Parameters
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nTotal Model Parameters:", total_parameters)


# 11. Test Model Forward Pass
dummy_input = torch.randint(
    low=0,
    high=config["vocab_size"],
    size=(2, 4),
    device=device
)

with torch.no_grad():

    logits = model(dummy_input)

print("\n========== FORWARD PASS TEST ==========")

print("Input Shape:", dummy_input.shape)
print("Logits Shape:", logits.shape)

print("\nCheckpoint Test Completed Successfully!")
