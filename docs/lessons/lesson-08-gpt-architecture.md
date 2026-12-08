
# Lesson 08: Building the GPT Architecture

## 1. Lesson Overview

In this lesson, we assembled the main GPT architecture by combining the components developed in previous lessons.

The model now includes:

1. Token Embeddings
2. Positional Embeddings
3. Multiple Transformer Blocks
4. Final Layer Normalization
5. Language Modeling Head
6. Next-token prediction
7. Autoregressive text generation

We also implemented automated tests to verify the model architecture and generation process.

---

## 2. Model Configuration

The model used in our experiments has the following configuration:

| Parameter | Value |
|---|---:|
| Vocabulary Size | 100 |
| Block Size | 8 |
| Embedding Dimension | 12 |
| Number of Attention Heads | 3 |
| Number of Transformer Blocks | 4 |
| Dropout | 0.1 |
| Batch Size | 2 |
| Total Parameters | 10,012 |

These are small experimental dimensions used to understand the architecture.

They are not intended to represent a production-scale GPT model.

---

## 3. Token Embeddings

Token Embeddings convert token IDs into learnable numerical vectors.

We use:

```python
self.token_embedding_table = nn.Embedding(
    vocab_size,
    embedding_dim
)
```

With our configuration:

- Vocabulary size = 100
- Embedding dimension = 12

Therefore, every token ID is represented by a vector containing 12 values.

For an input tensor:

```text
[Batch Size, Sequence Length]
```

with shape:

```text
[2, 4]
```

the Token Embeddings output has shape:

```text
[2, 4, 12]
```

---

## 4. Positional Embeddings

A Transformer needs information about the position of each token in the sequence.

We create a learnable positional embedding table:

```python
self.position_embedding_table = nn.Embedding(
    block_size,
    embedding_dim
)
```

During the forward pass:

```python
positions = torch.arange(
    T,
    device=idx.device
)
```

This creates position IDs.

For a sequence of four tokens:

```text
tensor([0, 1, 2, 3])
```

We retrieve their positional embeddings:

```python
position_embeddings = self.position_embedding_table(
    positions
)
```

The resulting shape is:

```text
[4, 12]
```

---

## 5. Combining Token and Positional Embeddings

We combine both embeddings using element-wise addition:

```python
x = token_embeddings + position_embeddings
```

The positional embeddings are broadcast across the batch dimension.

The resulting tensor shape is:

```text
[2, 4, 12]
```

Each token representation now contains both token identity and positional information.

---

## 6. Transformer Blocks

We use multiple Transformer Blocks to process the embedded sequence.

First, we calculate the dimension of each attention head:

```python
head_size = embedding_dim // num_heads
```

With our configuration:

```text
12 // 3 = 4
```

Each attention head has a dimension of 4.

We create the Transformer Blocks using:

```python
self.blocks = nn.ModuleList([
    TransformerBlock(
        n_embd=embedding_dim,
        num_heads=num_heads,
        head_size=head_size,
        block_size=block_size,
        dropout=dropout
    )
    for _ in range(num_layers)
])
```

Our model contains four Transformer Blocks.

During the forward pass:

```python
for block in self.blocks:
    x = block(x)
```

The output of each block becomes the input of the next block.

The tensor shape remains:

```text
[2, 4, 12]
```

The blocks transform the token representations without changing their sequence length or embedding dimension.

---

## 7. Final Layer Normalization

After processing the sequence through all Transformer Blocks, we apply a final Layer Normalization:

```python
self.ln_f = nn.LayerNorm(embedding_dim)
```

During the forward pass:

```python
x = self.ln_f(x)
```

This normalizes the final representations before they are passed to the prediction layer.

The shape remains:

```text
[2, 4, 12]
```

---

## 8. Language Modeling Head

The Language Modeling Head maps each token representation to a score for every token in the vocabulary.

We create it using:

```python
self.lm_head = nn.Linear(
    embedding_dim,
    vocab_size
)
```

Our dimensions are:

```text
Input Features: 12
Output Features: 100
```

During the forward pass:

```python
logits = self.lm_head(x)
```

The resulting shape is:

```text
[2, 4, 100]
```

This means:

- 2 sequences.
- 4 token positions per sequence.
- 100 possible vocabulary tokens for each position.

The output values are called **Logits**.

Logits are raw scores and are not probabilities.

---

## 9. Softmax and Probability Distribution

Softmax converts logits into a probability distribution.

The formula is:

\[
P(x_i)=\frac{e^{x_i}}{\sum_j e^{x_j}}
\]

In PyTorch:

```python
probabilities = torch.softmax(
    logits,
    dim=-1
)
```

We use `dim=-1` because the last dimension represents the vocabulary.

For each token position, the probabilities sum to approximately 1.

In our experiment:

```text
Sum of Probabilities: 1.0
```

**Important:**

The model's `forward()` method returns raw logits, not probabilities.

This is intentional because `CrossEntropyLoss` expects raw logits during training.

Softmax is applied when we need probabilities for token selection.

---

## 10. Selecting the Next Token

We explored two methods for selecting the next token.

### 10.1 Argmax (Greedy Selection)

Argmax selects the token with the highest probability.

```python
next_token_argmax = last_position_probabilities.argmax(
    dim=-1,
    keepdim=True
)
```

This method always selects the most probable token.

It does not use random sampling.

### 10.2 Multinomial Sampling

Multinomial sampling selects a token according to the probability distribution.

```python
next_token_sampling = torch.multinomial(
    last_position_probabilities,
    num_samples=1
)
```

Unlike Argmax, sampling can select a token that does not have the highest probability.

The selection is random, but weighted by the probabilities.

### 10.3 Why Use the Last Position?

The model produces predictions for every position.

However, when generating a new token after the complete input sequence, we only need the prediction from the last position:

```python
last_position_probabilities = probabilities[:, -1, :]
```

For our experiment:

```text
Original Probabilities Shape: [2, 4, 100]
Last Position Probabilities:  [2, 100]
```

Both selection methods produce:

```text
[2, 1]
```

One new token for each sequence in the batch.

---

## 11. Autoregressive Generation

Autoregressive generation means generating one token at a time.

Each generated token is appended to the existing sequence and becomes part of the input used to predict the next token.

For example:

```text
Initial:
[10, 20, 30, 40]

Predicted Token:
[55]

Updated Sequence:
[10, 20, 30, 40, 55]
```

The process repeats until the requested number of new tokens has been generated.

### 11.1 The Generate Method

We implemented the following method inside `GPTLanguageModel`:

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens):

    for _ in range(max_new_tokens):

        idx_cond = idx[:, -self.block_size:]

        logits = self(idx_cond)

        logits = logits[:, -1, :]

        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        idx = torch.cat(
            (idx, next_token),
            dim=1
        )

    return idx
```

### 11.2 Understanding the Generation Steps

**Step 1: Limit the Context**

```python
idx_cond = idx[:, -self.block_size:]
```

The model can only process sequences up to its configured block size.

We therefore keep the last `block_size` tokens.

**Step 2: Forward Pass**

```python
logits = self(idx_cond)
```

We pass the available context through the GPT model.

**Step 3: Get the Last Position**

```python
logits = logits[:, -1, :]
```

We only need the predictions from the last position.

**Step 4: Calculate Probabilities**

```python
probabilities = torch.softmax(logits, dim=-1)
```

We convert the raw logits into probabilities.

**Step 5: Sample the Next Token**

```python
next_token = torch.multinomial(
    probabilities,
    num_samples=1
)
```

We select one token for each sequence.

**Step 6: Append the New Token**

```python
idx = torch.cat(
    (idx, next_token),
    dim=1
)
```

We append the new token along the sequence dimension.

**Step 7: Return the Complete Sequence**

```python
return idx
```

The method returns the original prompt together with all generated tokens.

### 11.3 Why torch.no_grad()?

We use:

```python
@torch.no_grad()
```

Generation does not require gradient calculations.

This avoids storing unnecessary gradient information and reduces memory usage.

### 11.4 Evaluation Mode

Before generating tokens in our experiment, we use:

```python
model.eval()
```

This disables Dropout during inference.

Dropout is useful during training, but we do not want random dropout behavior during evaluation or generation.

---

## 12. Handling Block Size

Our model has:

```python
block_size = 8
```

This means the model can process at most eight tokens in one forward pass.

During generation, the sequence may become longer than eight tokens.

For example:

```text
Original Prompt:
[10, 20, 30, 40]

After Generation:
[10, 20, 30, 40, 55, 60, 70, 80, 90]
```

The complete sequence has nine tokens.

However, the model receives only the last eight:

```text
[20, 30, 40, 55, 60, 70, 80, 90]
```

The original sequence is preserved in the returned output.

This allows generation to continue without exceeding the model's context window.

---

## 13. Experiment Results

We tested the complete architecture using:

```python
vocab_size = 100
block_size = 8
embedding_dim = 12

num_heads = 3
num_layers = 4
dropout = 0.1

batch_size = 2
```

### 13.1 Forward Pass

Input:

```text
torch.Size([2, 4])
```

Logits:

```text
torch.Size([2, 4, 100])
```

Probabilities:

```text
torch.Size([2, 4, 100])
```

### 13.2 Next Token Selection

Last position probabilities:

```text
torch.Size([2, 100])
```

Argmax:

```text
torch.Size([2, 1])
```

Multinomial Sampling:

```text
torch.Size([2, 1])
```

### 13.3 Generation

Starting prompt:

```text
tensor([[40, 65, 43, 57]])
```

Generated sequence:

```text
tensor([[40, 65, 43, 57, 55, 4, 0, 81, 27, 82, 41, 38, 21, 38]])
```

Original sequence length:

```text
4
```

Generated sequence length:

```text
14
```

Number of new tokens:

```text
10
```

The generation experiment completed successfully.

### 13.4 Total Model Parameters

```text
10012
```

The generation method does not add trainable parameters.

---

## 14. Automated Tests

We created:

```text
tests/test_gpt.py
```

The file contains eight tests:

| Test | Purpose |
|---|---|
| `test_gpt_output_shape` | Verify logits dimensions |
| `test_gpt_number_of_blocks` | Verify the number of Transformer Blocks |
| `test_gpt_parameter_count` | Verify the total parameter count |
| `test_gpt_rejects_input_longer_than_block_size` | Verify the forward-pass context limit |
| `test_gpt_generation_shape` | Verify generated sequence dimensions |
| `test_gpt_generation_preserves_prompt` | Verify the original prompt is preserved |
| `test_gpt_generation_with_long_prompt` | Verify generation with a prompt longer than block_size |
| `test_gpt_generation_without_gradients` | Verify generation does not calculate gradients |

### 14.1 GPT Tests

Command:

```powershell
python -m pytest -v tests/test_gpt.py
```

Result:

```text
8 passed
```

### 14.2 Complete Project Tests

Command:

```powershell
python -m pytest -v
```

Final result:

```text
31 passed in 5.04s
```

All project tests passed.

---

## 15. Important Notes

The current model has a complete forward pass and autoregressive generation mechanism.

However, it has not yet been trained on language data.

Therefore, generated token IDs are currently random-looking outputs from an untrained model. Successful generation does not mean the model has learned grammar or language structure.

We also deliberately return raw logits from `forward()`.

This will allow us to use:

```python
loss = nn.CrossEntropyLoss()
```

in the upcoming training lessons without applying Softmax before the loss function.

---

## 16. Final Architecture

The complete architecture can be summarized as:

```text
Input Token IDs
       |
       v
Token Embeddings
       |
       +---- Positional Embeddings
       |
       v
Combined Embeddings
       |
       v
Transformer Block 1
       |
       v
Transformer Block 2
       |
       v
Transformer Block 3
       |
       v
Transformer Block 4
       |
       v
Final LayerNorm
       |
       v
Language Modeling Head
       |
       v
Raw Logits
       |
       v
Softmax
       |
       v
Next Token Selection
       |
       v
Append Token to Sequence
       |
       v
Repeat Generation
```

---

## 17. Lesson Completion

In this lesson, we successfully assembled the GPT architecture from the components developed in previous lessons.

We implemented:

- Token and Positional Embeddings.
- Multiple Transformer Blocks.
- Final Layer Normalization.
- Language Modeling Head.
- Logits and probability distributions.
- Argmax and Multinomial Sampling.
- Autoregressive Generation.
- Context-window handling.
- Automated GPT architecture and generation tests.

Final test result:

```text
31 passed
```

**Lesson 08 completed successfully.**

### Next Lesson

The next stage is to prepare the model for training:

- Input and target sequences.
- Next-token prediction targets.
- CrossEntropyLoss.
- Training batches.
- Training and validation loops.
- Model optimization.
