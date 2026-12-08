
# ==========================================
# 1. Imports
# ==========================================

import torch

from src.model.gpt import GPTLanguageModel


# ==========================================
# 2. Model Configuration
# ==========================================

vocab_size = 100
block_size = 8
embedding_dim = 12

num_heads = 3
num_layers = 4
dropout = 0.1

batch_size = 2


# ==========================================
# 3. Create Model
# ==========================================

model = GPTLanguageModel(
    vocab_size=vocab_size,
    block_size=block_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    dropout=dropout
)

# Disable Dropout during generation
model.eval()


# ==========================================
# 4. Create Input
# ==========================================

idx = torch.randint(
    0,
    vocab_size,
    (batch_size, 4)
)


# ==========================================
# 5. Forward Pass
# ==========================================

logits = model(idx)

probabilities = torch.softmax(
    logits,
    dim=-1
)


# ==========================================
# 6. Display Model Results
# ==========================================

print("Input IDs:")
print(idx)

print("\nInput Shape:")
print(idx.shape)

print("\nNumber of Transformer Blocks:")
print(len(model.blocks))

print("\nFinal LayerNorm:")
print(model.ln_f)

print("\nLanguage Modeling Head:")
print(model.lm_head)

print("\nLogits Shape:")
print(logits.shape)

print("\nProbabilities Shape:")
print(probabilities.shape)


# ==========================================
# 7. Inspect Probability Distribution
# ==========================================

first_distribution = probabilities[0, 0]

print("\nFirst Token - Probabilities:")
print(first_distribution)

print("\nSum of Probabilities:")
print(first_distribution.sum().item())

print("\nMaximum Probability:")
print(first_distribution.max().item())


# ==========================================
# 8. Get Last Position Probabilities
# ==========================================

last_position_probabilities = probabilities[:, -1, :]

print("\nLast Position Probabilities Shape:")
print(last_position_probabilities.shape)


# ==========================================
# 9. Method One: Argmax (Greedy)
# ==========================================

next_token_argmax = last_position_probabilities.argmax(
    dim=-1,
    keepdim=True
)

print("\nNext Token - Argmax:")
print(next_token_argmax)

print("\nArgmax Shape:")
print(next_token_argmax.shape)


# ==========================================
# 10. Method Two: Multinomial Sampling
# ==========================================

next_token_sampling = torch.multinomial(
    last_position_probabilities,
    num_samples=1
)

print("\nNext Token - Multinomial Sampling:")
print(next_token_sampling)

print("\nSampling Shape:")
print(next_token_sampling.shape)


# ==========================================
# 11. Autoregressive Generation
# ==========================================

# Use the first sample as the starting prompt
prompt = idx[:1, :]

max_new_tokens = 10

generated_tokens = model.generate(
    prompt,
    max_new_tokens=max_new_tokens
)

print("\nGeneration:")
print("Starting Prompt:")
print(prompt)

print("\nGenerated Sequence:")
print(generated_tokens)

print("\nOriginal Sequence Length:")
print(prompt.shape[1])

print("\nGenerated Sequence Length:")
print(generated_tokens.shape[1])

print("\nNumber of New Tokens:")
print(generated_tokens.shape[1] - prompt.shape[1])


# ==========================================
# 12. Model Parameters
# ==========================================

print("\nModel Parameters:")
print(sum(p.numel() for p in model.parameters()))
