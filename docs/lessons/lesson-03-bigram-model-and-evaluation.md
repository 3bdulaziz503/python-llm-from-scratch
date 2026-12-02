# Lesson 03: Bigram Language Model and Evaluation

## 1. Introduction

In this lesson, we built, trained, and evaluated a Bigram Language Model using PyTorch.

The model was trained on the Tiny Shakespeare dataset using a character-level tokenizer.

The main objectives were:

- Understand the Bigram Language Model architecture.
- Build a neural language model using PyTorch.
- Train the model using Cross Entropy Loss.
- Understand Backpropagation and the AdamW optimizer.
- Evaluate the model using Training Loss and Validation Loss.
- Understand and calculate Perplexity.
- Save and restore the best model checkpoint.

## 2. Bigram Language Model

A Bigram Language Model predicts the next character based only on the current character.

For example:

Input character: `H`

The model attempts to predict the next character based on the learned probabilities.

Unlike more advanced language models, a Bigram model does not use a long context of previous characters.

## 3. Model Architecture

The model uses a PyTorch embedding layer:

```python
self.token_embedding_table = nn.Embedding(
    vocab_size,
    vocab_size
)
```

The embedding table maps each input character to a vector of size equal to the vocabulary size.

The model produces logits representing scores for all possible next characters.

For this experiment:

- Vocabulary Size: 65
- Input Batch Shape: (32, 8)
- Output Logits Shape: (32, 8, 65)

## 4. Loss Function

We used Cross Entropy Loss to measure the difference between the model's predictions and the actual next characters.

```python
loss_function = nn.CrossEntropyLoss()
```

A lower loss generally indicates better predictions.

## 5. Training Process

The model was trained using the following configuration:

| Parameter | Value |
|---|---:|
| Batch Size | 32 |
| Block Size | 8 |
| Maximum Iterations | 1000 |
| Learning Rate | 0.001 |
| Evaluation Interval | 100 |
| Vocabulary Size | 65 |

The training loop includes:

1. Get a batch of training data.
2. Perform a forward pass.
3. Calculate the loss.
4. Zero the previous gradients.
5. Perform backpropagation.
6. Update model weights using AdamW.
7. Evaluate training and validation loss.

## 6. Training and Validation Loss

Training Loss measures the model's performance on training data.

Validation Loss measures its performance on separate validation data that is not used for updating model weights.

Comparing these values helps us monitor model performance and detect possible overfitting.

## 7. Best Model Checkpoint

During training, we monitored Validation Loss.

Whenever Validation Loss improved, the model's state was saved.

```python
torch.save(
    best_model_state,
    BEST_MODEL_PATH
)
```

After training, the best model weights were restored:

```python
model.load_state_dict(best_model_state)
```

We also implemented Early Stopping to stop training when validation performance stopped improving for the configured patience period.

## 8. Model Evaluation

After restoring the best model, we evaluated its performance on both datasets using `estimate_loss()`.

```python
final_losses = estimate_loss()

train_loss = final_losses['train']
val_loss = final_losses['val']
```

This provides an average loss estimate across multiple batches instead of relying on the last training batch.

## 9. Perplexity

Perplexity is a metric used to measure how uncertain a language model is when predicting the next token.

It is calculated by exponentiating the loss:

\[
PPL = e^{Loss}
\]

A lower Perplexity generally indicates better predictive performance when comparing models evaluated on the same data and under the same conditions.

We calculated Perplexity using Python's `math` library:

```python
train_perplexity = math.exp(train_loss)
val_perplexity = math.exp(val_loss)
```

## 10. Experimental Results

The final evaluation produced the following results:

| Metric | Result |
|---|---:|
| Vocabulary Size | 65 |
| Training Loss | 3.6676 |
| Validation Loss | 3.6603 |
| Training Perplexity | 39.1595 |
| Validation Perplexity | 38.8727 |

### Results Analysis

- Training Loss and Validation Loss are very close.
- The small difference between the two losses does not indicate obvious overfitting.
- Training and Validation Perplexity are also close.
- The model learned useful character-level patterns from the Shakespeare dataset.

These results are encouraging for a simple Bigram model, although the model still has considerable uncertainty when predicting the next character.

## 11. Conclusion

In this lesson, we successfully built, trained, and evaluated a Bigram Language Model using PyTorch.

We learned about:

- Neural embeddings.
- Forward propagation.
- Cross Entropy Loss.
- Backpropagation.
- AdamW optimization.
- Training and validation.
- Model checkpointing.
- Early Stopping.
- Perplexity.

This lesson establishes the foundation for understanding more advanced language model architectures.

**Next Step:** Continue toward more advanced neural language models and introduce longer context representations.
