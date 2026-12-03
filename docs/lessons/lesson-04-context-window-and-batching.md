
# Lesson 04: Context Window and Batching

## 1. Introduction

In this lesson, we learned how a language model uses previous tokens to predict the next token.

We explored Context Window, Sliding Window, Batching, random sampling, and the `get_batch` function using PyTorch.

We also applied these concepts to the Tiny Shakespeare dataset.

## 2. Learning Objectives

By the end of this lesson, we should understand:

- What a Context Window is.
- What `block_size` means.
- How Sliding Window works.
- What `batch_size` means.
- How to create input and target sequences.
- How to use `torch.stack`.
- How to select random training samples.
- How to implement `get_batch`.
- The difference between training and validation data.
- How to verify input-target alignment.

## 3. Context Window

A Context Window is the number of previous tokens available to a language model when predicting the next token.

For example:

```python
text = "HELLO"
block_size = 3
```

The vocabulary is:

```text
['E', 'H', 'L', 'O']
```

The encoded text is:

```text
[1, 0, 2, 2, 3]
```

With `block_size = 3`:

```text
Input X:  [1, 0, 2]
Target Y: [0, 2, 2]
```

The input contains three tokens, and the target contains the next three tokens, shifted by one position.

## 4. Sliding Window

Sliding Window moves through the text one position at a time.

For the text `HELLO` and `block_size = 3`:

```text
Window 1:
Input X: HEL
Target Y: ELL

Window 2:
Input X: ELL
Target Y: LLO
```

Each window provides a new training example.

## 5. Batch Size and Block Size

Two important parameters:

### batch_size

The number of independent sequences processed together in one batch.

### block_size

The number of tokens in each input sequence.

For example:

```python
batch_size = 4
block_size = 8
```

The shapes are:

```text
X shape: [4, 8]
Y shape: [4, 8]
```

The total number of prediction positions is:

```text
4 * 8 = 32
```

In general:

```text
Total Prediction Positions = batch_size * block_size
```

## 6. Creating Batches with torch.stack

We used `torch.stack` to combine multiple sequences into one tensor.

Example:

```python
data = torch.tensor([1, 0, 2, 2, 3])

batch_size = 2
block_size = 3

ix = torch.tensor([0, 1])

x = torch.stack([
    data[i:i + block_size]
    for i in ix
])

y = torch.stack([
    data[i + 1:i + block_size + 1]
    for i in ix
])
```

Expected output:

```text
Input X:
tensor([
    [1, 0, 2],
    [0, 2, 2]
])

Target Y:
tensor([
    [0, 2, 2],
    [2, 2, 3]
])
```

Both tensors have shape:

```text
[2, 3]
```

## 7. Random Sampling and get_batch

Instead of manually choosing starting positions, we can select them randomly.

We use:

```python
torch.randint(
    len(data) - block_size,
    (batch_size,)
)
```

This selects random starting positions.

We then create input and target sequences:

```python
def get_batch(data, batch_size, block_size):

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x, y
```

The function returns two tensors:

- X: Input sequences.
- Y: Next-token target sequences.

We also used:

```python
torch.manual_seed(42)
```

This makes random sampling reproducible for the same random operations and execution order.

## 8. Applying get_batch to Tiny Shakespeare

We applied the function to our actual training and validation datasets.

The tokenizer vocabulary size is:

```text
65
```

Dataset information:

| Dataset | Number of Tokens |
|---|---:|
| Training | 1,003,854 |
| Validation | 111,540 |

Batch parameters:

```python
batch_size = 4
block_size = 8
```

Expected batch shapes:

```text
Training X: [4, 8]
Training Y: [4, 8]

Validation X: [4, 8]
Validation Y: [4, 8]
```

The same `get_batch` function can sample from either dataset.

However, their purposes are different:

- Training data is used to update model parameters.
- Validation data is used to evaluate model performance and does not update model parameters.

## 9. Input-Target Alignment Test

We verified that the target sequence is shifted by one position:

```python
assert torch.equal(
    train_x[:, 1:],
    train_y[:, :-1]
)

assert torch.equal(
    val_x[:, 1:],
    val_y[:, :-1]
)
```

Expected output:

```text
Training alignment: PASSED
Validation alignment: PASSED

All batch tests completed successfully!
```

This confirms that the input and target sequences are correctly aligned.

## 10. Understanding Block Size

We tested different context window sizes while keeping `batch_size = 4`.

| block_size | X Shape | Y Shape | Prediction Positions |
|---:|---|---|---:|
| 4 | [4, 4] | [4, 4] | 16 |
| 8 | [4, 8] | [4, 8] | 32 |
| 16 | [4, 16] | [4, 16] | 64 |
| 32 | [4, 32] | [4, 32] | 128 |

Increasing `block_size` allows the model to use a longer context.

However, a larger context window generally requires more computation and memory.

## 11. Causal Context

In GPT-style language models, each position must predict the next token without seeing future tokens.

This is achieved using a mechanism called Causal Masking.

A position can use the tokens available up to that position, but it cannot access future tokens.

We will study the implementation of this mechanism in a later lesson.

## 12. Training Loss and Validation Loss

Training Loss measures prediction error on training data.

Validation Loss measures prediction error on validation data.

A lower loss generally indicates better predictions.

The Generalization Gap can be calculated as:

```text
Generalization Gap = Validation Loss - Training Loss
```

A large positive gap may indicate overfitting.

However, we must consider both loss values and their difference.

A small gap alone does not guarantee good model performance.

## 13. Experiments

The following experiments were completed:

| File | Purpose |
|---|---|
| `context_window_demo.py` | Context Window and Sliding Window |
| `batching_demo.py` | Creating batches with torch.stack |
| `get_batch_demo.py` | Random sampling and get_batch |
| `get_batch_shakespeare.py` | Applying get_batch to Tiny Shakespeare |
| `block_size_demo.py` | Comparing different block sizes |

## 14. How to Run the Experiments

From the project root directory:

```powershell
python .\experiments\context_window_demo.py

python .\experiments\batching_demo.py

python .\experiments\get_batch_demo.py

python -m experiments.get_batch_shakespeare

python -m experiments.block_size_demo
```

Note:

The Tiny Shakespeare experiments use imports from the project package, so they should be executed with `python -m`.

## 15. Conclusion

In this lesson, we learned how to prepare batches of input and target sequences for language model training.

We understood how Context Window controls the amount of available context and how `get_batch` selects random training examples.

We also applied batching to the Tiny Shakespeare dataset and verified input-target alignment successfully.

These concepts prepare us for building more advanced language model architectures.

**Lesson 04 completed.**
