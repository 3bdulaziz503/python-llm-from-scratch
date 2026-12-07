# Lesson 05: Causal Self-Attention

## 1. Introduction

In this lesson, we learned how Self-Attention allows each token to build a context-aware representation by considering other tokens in the same sequence.

We then introduced **Causal Self-Attention**, which prevents a token from attending to future tokens.

This restriction is essential for autoregressive language models because they generate text from left to right and must not use future information when predicting the next token.

## 2. Learning Objectives

By the end of this lesson, we understand:

- The roles of Query, Key, and Value.
- How attention scores are calculated.
- Why attention scores are scaled.
- How Softmax converts scores into attention weights.
- How the weighted sum produces the attention output.
- Why causal masking is necessary.
- How to implement a complete Causal Self-Attention pipeline using PyTorch.

## 3. Query, Key, and Value

Given an input tensor X, we create three representations using separate linear layers:

```python
W_query = nn.Linear(embedding_dim, embedding_dim)
W_key = nn.Linear(embedding_dim, embedding_dim)
W_value = nn.Linear(embedding_dim, embedding_dim)

Q = W_query(X)
K = W_key(X)
V = W_value(X)
```

Their roles:

- **Query (Q):** Represents what a token is looking for.
- **Key (K):** Represents what each token offers for matching.
- **Value (V):** Contains the information that will be combined to produce the output.

Each input token produces its own Query, Key, and Value vectors.

## 4. Attention Scores

We calculate how strongly each token should attend to other tokens using Query and Key:

\[
Scores = QK^T
\]

In PyTorch:

```python
scores = Q @ K.transpose(-2, -1)
```

For a sequence of length 4, the attention score matrix has shape:

```text
[1, 4, 4]
```

The final two dimensions represent the relationships between the four query positions and the four key positions.

## 5. Scaling Attention Scores

We divide the scores by the square root of the Key dimension:

\[
ScaledScores = \frac{QK^T}{\sqrt{d_k}}
\]

In PyTorch:

```python
scores = scores / (embedding_dim ** 0.5)
```

This helps prevent excessively large scores from making Softmax distributions too concentrated.

The general formula uses the Key dimension \(d_k\), rather than assuming it always equals the input embedding dimension.

In a more general implementation, we can obtain the Key dimension directly:

```python
d_k = K.size(-1)
scores = scores / (d_k ** 0.5)
```

This makes the implementation independent of the input embedding dimension, as long as the Key dimension is correctly used for scaling.

## 6. Causal Masking

A causal mask prevents a token from accessing future positions.

We create a lower-triangular matrix:

```python
mask = torch.tril(
    torch.ones(sequence_length, sequence_length)
)

mask = mask.bool()
```

For a sequence of length 4:

```text
tensor([[ True, False, False, False],
        [ True,  True, False, False],
        [ True,  True,  True, False],
        [ True,  True,  True,  True]])
```

The lower-triangular structure allows each position to access itself and previous positions only.

We then replace disallowed attention scores with negative infinity:

```python
masked_scores = scores.masked_fill(
    ~mask,
    float("-inf")
)
```

After Softmax, these positions receive zero attention weight.

## 7. Softmax

Softmax converts the masked attention scores into normalized attention weights:

```python
attention_weights = F.softmax(
    masked_scores,
    dim=-1
)
```

The weights in each row sum to 1.

This means each token distributes its attention across the positions it is allowed to access.

## 8. Weighted Sum

Finally, we multiply the attention weights by the Value matrix:

\[
Output = AttentionWeights \times V
\]

In PyTorch:

```python
output = attention_weights @ V
```

The output contains a new context-aware representation for every token.

## 9. Complete Attention Pipeline

The complete process is:

```text
Input X
  |
  +----> Query (Q)
  |
  +----> Key (K)
  |
  +----> Value (V)
             |
             v
       Attention Scores
             |
             v
           Scaling
             |
             v
        Causal Mask
             |
             v
           Softmax
             |
             v
      Attention Weights
             |
             v
     Weighted Sum with V
             |
             v
           Output
```

Mathematically:

\[
Attention(Q,K,V) =
Softmax\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
\]

Here, \(M\) is the additive causal mask:

- Allowed positions receive 0.
- Disallowed future positions receive negative infinity (\(-\infty\)).

Adding this mask before Softmax ensures that future positions receive zero attention weight.

This mathematical formulation is equivalent to the `masked_fill` implementation used in our experiment.

## 10. Experiments

We used three experiments to understand the process progressively.

### 10.1 Attention Pipeline

File:

`experiments/attention_pipeline_demo.py`

Demonstrates:

- Defining Query, Key, and Value.
- Calculating attention scores.
- Scaling the scores.
- Applying Softmax.
- Calculating the weighted sum.

This is a simplified single-query example that introduces the mathematical pipeline.

### 10.2 Causal Mask

File:

`experiments/causal_mask_demo.py`

Demonstrates:

- Creating a lower-triangular causal mask.
- Applying the mask to attention scores.
- Replacing future-position scores with negative infinity.
- Applying Softmax.
- Checking that each row sums to 1.

### 10.3 Causal Self-Attention

File:

`experiments/causal_self_attention_demo.py`

Combines the main concepts into one implementation:

- Input tensor.
- Query, Key, and Value projections.
- Attention score calculation.
- Scaling.
- Causal masking.
- Softmax.
- Weighted sum.

Configuration:

```python
batch_size = 1
sequence_length = 4
embedding_dim = 8
```

Expected tensor shapes:

| Tensor | Shape |
|---|---|
| X | `[1, 4, 8]` |
| Q | `[1, 4, 8]` |
| K | `[1, 4, 8]` |
| V | `[1, 4, 8]` |
| Scores | `[1, 4, 4]` |
| Attention Weights | `[1, 4, 4]` |
| Output | `[1, 4, 8]` |

## 11. Running the Experiments

Run the experiments from the project root:

```powershell
python -m experiments.attention_pipeline_demo

python -m experiments.causal_mask_demo

python -m experiments.causal_self_attention_demo
```

## 12. Verification Results

All three experiments ran successfully.

Verified results:

- Attention weights sum to 1.
- Future positions receive zero attention weight.
- The causal mask has the expected lower-triangular structure.
- Query, Key, and Value have the expected shapes.
- The output preserves the sequence length and embedding dimension.

The integrated experiment produced:

```text
Input Shape:             [1, 4, 8]
Attention Weights Shape: [1, 4, 4]
Output Shape:            [1, 4, 8]
```

## 13. Important Concepts

### Why do we need Causal Masking?

An autoregressive language model predicts the next token using the tokens that came before it.

For example:

```text
The cat is
```

When predicting the next token, the model must not access words that have not yet been generated.

Causal masking enforces this rule during training and generation.

### Does Attention Change the Sequence Length?

No.

For this experiment:

```text
Input:  [1, 4, 8]
Output: [1, 4, 8]
```

Attention changes the representation of each token, not the number of tokens or the embedding dimension.

## 14. Summary

In this lesson, we built the foundation of Causal Self-Attention.

We learned how tokens use Query, Key, and Value to calculate attention, how Softmax produces attention weights, and how causal masking prevents access to future tokens.

This foundation prepares us for the next step: **Multi-Head Attention**, where multiple attention heads learn different relationships in parallel.