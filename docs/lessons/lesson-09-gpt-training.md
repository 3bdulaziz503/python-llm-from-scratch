# Lesson 09: GPT Training

## 1. Lesson Objectives

In this lesson, we learned how to train our GPT language model using PyTorch.

By the end of this lesson, we implemented:

1. Loading training and validation datasets.
2. Creating input and target batches.
3. Understanding next-token prediction.
4. Calculating Cross-Entropy Loss.
5. Training the model using Backpropagation.
6. Evaluating the model on training and validation data.
7. Saving and loading the best model checkpoint.
8. Generating text using the trained GPT model.

---

## 2. Loading the Datasets

We used the Tiny Shakespeare dataset prepared in Lesson 02.

The dataset was loaded using:

```python
train_data, val_data = load_datasets()
```

Dataset information:

| Dataset | Number of Tokens |
|---|---:|
| Training | 1,003,854 |
| Validation | 111,540 |

Each character is represented by a numerical token ID.

Our character-level vocabulary contains:

```text
Vocabulary Size: 65
```

The dataset tensors use `torch.long` because embedding layers expect integer token IDs.

---

## 3. Creating Batches

We used the `get_batch()` function from:

```text
src/data/batching.py
```

Its purpose is to select random sequences from the dataset.

Training configuration:

```python
batch_size = 16
block_size = 8
```

The function returns two tensors:

- `X`: Input sequences.
- `Y`: Target sequences.

Example:

```text
X = HELLO
Y = ELLO...
```

More precisely, for a sequence:

```text
Input:  H E L
Target: E L L
```

The target is shifted one character to the right.

This teaches the model to predict the next character at every position.

Expected batch shapes:

```text
X: torch.Size([16, 8])
Y: torch.Size([16, 8])
```

---

## 4. Forward Pass

We pass the input batch to our GPT model:

```python
logits = model(X)
```

The model produces logits representing its predictions for every vocabulary token.

The output shape is:

```text
Logits Shape: [16, 8, 65]
```

Meaning:

- `16`: Number of sequences in the batch.
- `8`: Number of characters in each sequence.
- `65`: Number of possible vocabulary tokens.

Each position has 65 prediction scores.

---

## 5. Calculating Cross-Entropy Loss

PyTorch's `CrossEntropyLoss` expects:

- Predictions with shape `[number_of_predictions, number_of_classes]`.
- Targets with shape `[number_of_predictions]`.

Therefore, we reshape the tensors:

```python
B, T, C = logits.shape

logits_flat = logits.reshape(B * T, C)
targets_flat = Y.reshape(B * T)
```

The resulting shapes are:

```text
Logits: [128, 65]
Targets: [128]
```

Because:

```text
16 × 8 = 128
```

We then calculate the loss:

```python
loss = loss_function(
    logits_flat,
    targets_flat
)
```

The loss measures how far the model's predictions are from the correct next tokens.

A lower loss generally indicates better prediction performance.

Important: We pass raw logits to `CrossEntropyLoss`. We do not apply Softmax before calculating the loss.

---

## 6. Training the Model

We used the AdamW optimizer:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)
```

The training process follows four main operations.

### 6.1 Clear Previous Gradients

```python
optimizer.zero_grad()
```

PyTorch accumulates gradients by default.

We clear the previous gradients before calculating new ones.

### 6.2 Forward Pass

```python
logits = model(X)
```

The input passes through the GPT architecture to produce predictions.

### 6.3 Backpropagation

```python
loss.backward()
```

PyTorch calculates gradients for the model parameters.

These gradients indicate how each parameter contributes to the current loss.

### 6.4 Update Parameters

```python
optimizer.step()
```

The optimizer uses the gradients to update the model parameters.

The four operations together form one training step.

---

## 7. Training and Validation Evaluation

We implemented:

```python
@torch.no_grad()
def estimate_loss():
```

This function estimates the average loss for both datasets.

We use:

```python
model.eval()
```

to switch the model into evaluation mode.

We also use:

```python
torch.no_grad()
```

to disable gradient tracking during evaluation.

This reduces unnecessary computation and memory usage.

After evaluation, we restore training mode:

```python
model.train()
```

Our evaluation configuration:

```python
max_iters = 1000
eval_interval = 100
eval_iters = 10
```

This means:

- Train for up to 1000 iterations.
- Evaluate every 100 iterations.
- Average 10 batches for each evaluation split.

---

## 8. Saving the Best Checkpoint

We save the model whenever its validation loss improves.

Checkpoint path:

```text
checkpoints/gpt_best.pt
```

The checkpoint contains:

- Training iteration.
- Model state dictionary.
- Optimizer state dictionary.
- Validation loss.
- Model configuration.

Example:

```python
checkpoint = {
    "iteration": iteration,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "validation_loss": validation_loss,
    "config": {
        "vocab_size": vocab_size,
        "block_size": block_size,
        "embedding_dim": embedding_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "dropout": dropout
    }
}
```

We use `torch.save()` to save the checkpoint.

---

## 9. Loading the Checkpoint

We created:

```text
experiments/load_checkpoint_demo.py
```

We load the checkpoint using:

```python
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)
```

Then we recreate the model using its saved configuration and restore its parameters:

```python
model.load_state_dict(
    checkpoint["model_state_dict"]
)
```

The loaded model contains:

```text
Training Iteration: 1000
Validation Loss: 2.5243167877197266
Total Model Parameters: 9137
```

We also tested the model with a sample input:

```text
Input Shape:  torch.Size([2, 4])
Logits Shape: torch.Size([2, 4, 65])
```

The test completed successfully.

---

## 10. Text Generation

We created:

```text
experiments/generate_text_demo.py
```

We used the following prompt:

```python
prompt = "ROMEO:"
```

And generated:

```python
max_new_tokens = 300
```

The model generates one token at a time using its `generate()` method.

The process is:

1. Pass the current sequence to the model.
2. Select the logits of the last position.
3. Apply Softmax to obtain probabilities.
4. Sample the next token using `torch.multinomial`.
5. Append the new token to the sequence.
6. Repeat until the requested number of tokens is generated.

Finally, we decode the token IDs back into text.

### Generation Results

The generated output contained some recognizable patterns, punctuation, and fragments resembling English words.

However, the generated text was still largely incoherent.

This is expected because our current model is deliberately small and uses a short context window.

---

## 11. Training Results

We trained the model for 1000 iterations.

The following table shows the observed evaluation results:

| Iteration | Training Loss | Validation Loss |
|---:|---:|---:|
| 0 | 4.3039 | 4.3335 |
| 100 | 3.4418 | 3.4400 |
| 200 | 3.2313 | 3.2338 |
| 300 | 3.0187 | 3.0554 |
| 400 | 2.9177 | 2.9583 |
| 500 | 2.8405 | 2.8675 |
| 600 | 2.7824 | 2.7573 |
| 700 | 2.7499 | 2.7097 |
| 800 | 2.6678 | 2.6615 |
| 900 | 2.5908 | 2.6276 |
| 1000 | 2.6834 | 2.5243 |

Final evaluation:

```text
Training Loss:   2.6833605766296387
Validation Loss: 2.5243167877197266
```

The best checkpoint was saved after the final evaluation at iteration 1000.

The results show that the model learned useful statistical patterns from the training dataset.

However, lower loss does not automatically mean that the model can generate coherent paragraphs.

---

## 12. Important Observations

1. The model successfully completed its training loop.
2. Training and validation loss decreased substantially.
3. The checkpoint was saved and loaded successfully.
4. The model generated new characters from the prompt.
5. Generated text quality remains limited.

The current model configuration is:

| Parameter | Value |
|---|---:|
| Vocabulary Size | 65 |
| Block Size | 8 |
| Embedding Dimension | 12 |
| Number of Heads | 3 |
| Number of Transformer Layers | 4 |
| Dropout | 0.1 |
| Total Parameters | 9,137 |

The short context window of 8 characters limits how much previous text the model can consider.

The small embedding dimension and limited training also restrict its language modeling ability.

This model is an educational implementation, not a production-ready language model.

---

## 13. Lesson Summary

In this lesson, we completed the essential GPT training workflow:

- Dataset loading.
- Batch preparation.
- Next-token target shifting.
- Forward pass.
- Cross-Entropy Loss.
- Backpropagation.
- Optimizer updates.
- Training and validation evaluation.
- Best checkpoint saving.
- Checkpoint loading.
- Text generation.

We now have a complete training pipeline for our GPT model.

**Next:** We can move toward improving the model and understanding how training configuration, context length, model capacity, and data affect its performance.