
# ==========================================
# Lesson 04: Context Window
# Step 1: Understanding Context Window
# ==========================================

# 1. Import PyTorch
import torch

# 2. Create a small text sample
text = "HELLO"

# 3. Create the vocabulary
chars = sorted(list(set(text)))

# 4. Create character-to-number mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# 5. Encode the text into numbers
encoded_text = [stoi[ch] for ch in text]

# 6. Convert the encoded text into a PyTorch tensor
data = torch.tensor(encoded_text, dtype=torch.long)

# 7. Define the context window size
block_size = 3

# 8. Create input sequence X
x = data[:block_size]

# 9. Create target sequence Y
y = data[1:block_size + 1]

# 10. Display the results
print("Original text:", text)
print("Vocabulary:", chars)
print("Character mapping:", stoi)
print("Encoded text:", data.tolist())

print("\nInput X:", x.tolist())
print("Target Y:", y.tolist())

# 11. Decode X and Y back into characters
itos = {i: ch for ch, i in stoi.items()}

print("\nInput characters:", "".join(itos[i.item()] for i in x))
print("Target characters:", "".join(itos[i.item()] for i in y))


# ==========================================
# Step 2: Sliding Window
# ==========================================

print("\n========== Sliding Window ==========")

# Move through the text one position at a time
for i in range(len(data) - block_size):

    # Get a chunk containing context + next target
    chunk = data[i:i + block_size + 1]

    # Input contains all characters except the last
    x = chunk[:-1]

    # Target contains all characters except the first
    y = chunk[1:]

    # Convert numbers back to characters
    input_text = "".join(itos[token.item()] for token in x)
    target_text = "".join(itos[token.item()] for token in y)

    print(f"Window {i + 1}:")
    print("Input X:", input_text)
    print("Target Y:", target_text)
    print("--------------------")
