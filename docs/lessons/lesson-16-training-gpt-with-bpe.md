# Lesson 16 — Training GPT with BPE

## 1. Learning Objectives

By the end of this lesson, we will understand how to:

1. Measure the actual time spent training a GPT model.
2. Calculate the total number of input tokens processed during training.
3. Calculate training throughput (tokens per second).
4. Count the total number of model parameters.
5. Integrate training metrics into the GPT training pipeline.
6. Save training metrics separately from training history.
7. Design controlled experiments comparing Character and BPE tokenization.
8. Train GPT models on both English and Arabic datasets.
9. Compare training performance across four experiments.
10. Evaluate generated text using diversity, repetition, and entropy metrics.
11. Understand the limitations of comparing different tokenization strategies.

---

## 2. Introduction

In Lesson 15, we integrated the BPE tokenizer into our GPT training pipeline.

Our training pipeline can now support:

- English Character Tokenization.
- English BPE Tokenization.
- Arabic Character Tokenization.
- Arabic BPE Tokenization.

However, successfully training a model does not automatically tell us whether one tokenizer is more efficient than another.

We need measurable evidence.

In this lesson, we will extend our training pipeline with additional metrics and perform controlled experiments to compare the two tokenization strategies.

Our main objective is to evaluate both training performance and generated text quality.

### 2.1 What Are We Measuring?

We will focus on four main areas:

| Area | Metrics |
|---|---|
| Training performance | Training time, tokens per second |
| Computational size | Model parameters |
| Tokenization efficiency | Vocabulary size, token count |
| Generated text quality | Distinct-n, repetition, entropy, character distribution |

We will also preserve training history to observe how training and validation losses change over time.

---

## 3. Training Metrics

Training metrics help us understand how efficiently a model is trained.

Instead of relying only on training loss, we can measure how much data the model processes and how long the training process takes.

We created a dedicated module:

`src/training/training_metrics.py`

This module contains four functions:

1. `calculate_tokens_processed()`
2. `calculate_elapsed_time()`
3. `calculate_tokens_per_second()`
4. `calculate_model_parameters()`

Separating these calculations into an independent module makes the code easier to test, reuse, and maintain.

---

## 4. Calculating Tokens Processed

The first metric measures the total number of input tokens processed during training.

For each training step, the model receives a batch containing multiple sequences.

The number of input tokens per step is:

\[
Tokens_{step} = BatchSize \times BlockSize
\]

The total number of input tokens is:

\[
TotalTokens = BatchSize \times BlockSize \times TrainingSteps
\]

### 4.1 Example

Our main experiments use:

```python
batch_size = 16
block_size = 8
training_steps = 3000
```

Tokens processed per step:

\[
16 \times 8 = 128
\]

Total input tokens:

\[
128 \times 3000 = 384000
\]

Therefore, each experiment processes:

**384,000 input tokens.**

### 4.2 Implementation

```python
def calculate_tokens_processed(batch_size, block_size, training_steps):

    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")

    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be an integer.")

    if isinstance(training_steps, bool) or not isinstance(training_steps, int):
        raise TypeError("training_steps must be an integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    if block_size <= 0:
        raise ValueError("block_size must be greater than zero.")

    if training_steps < 0:
        raise ValueError("training_steps cannot be negative.")

    tokens_per_step = batch_size * block_size

    total_tokens = tokens_per_step * training_steps

    return total_tokens
```

### 4.3 Important Note: Input Tokens vs Target Tokens

Our calculation counts input tokens only.

During language model training, the input sequence and its target sequence are used to calculate the prediction loss.

We do not add the target tokens to the input token count in this metric.

This is an explicit measurement convention, not a claim that the model performs only one operation per input token.

---

## 5. Measuring Training Time

Training time measures how long the actual training loop takes.

We use Python's high-resolution performance counter to measure elapsed time.

Conceptually:

```python
start_time = time.perf_counter()

# Training loop

end_time = time.perf_counter()

training_time = end_time - start_time
```

### 5.1 Implementation

```python
def calculate_elapsed_time(start_time, end_time):

    if isinstance(start_time, bool) or not isinstance(start_time, (int, float)):
        raise TypeError("start_time must be a number.")

    if isinstance(end_time, bool) or not isinstance(end_time, (int, float)):
        raise TypeError("end_time must be a number.")

    if isinstance(start_time, float) and not math.isfinite(start_time):
        raise ValueError("start_time must be finite.")

    if isinstance(end_time, float) and not math.isfinite(end_time):
        raise ValueError("end_time must be finite.")

    if start_time < 0:
        raise ValueError("start_time cannot be negative.")

    if end_time < 0:
        raise ValueError("end_time cannot be negative.")

    if end_time < start_time:
        raise ValueError("end_time cannot be earlier than start_time.")

    elapsed_time = end_time - start_time

    return elapsed_time
```

### 5.2 Why Separate Training Time from Total Runtime?

The training process includes more than model optimization.

Other operations include:

- Loading datasets.
- Building tokenizers.
- Encoding text.
- Evaluating the model.
- Saving checkpoints.
- Writing CSV reports.

We therefore measure two different durations:

**Training Time**

The time spent in the actual training loop.

**Total Runtime**

The time from the beginning to the end of the complete experiment.

This distinction is important when comparing different tokenizers because preprocessing costs may differ significantly.

### 5.3 CUDA Synchronization

GPU operations are asynchronous.

A timing measurement may finish before all previously submitted GPU operations have completed.

For accurate GPU timing, synchronization is needed at the appropriate measurement boundaries.

Our training implementation includes CUDA synchronization around the measured training segments.

The experiments documented in this lesson were performed on CPU.

---

## 6. Measuring Training Throughput

Throughput measures how many input tokens the model processes per second.

The formula is:

\[
Throughput = \frac{TotalTokens}{TrainingTime}
\]

### 6.1 Example

For ENG-CHAR:

- Total input tokens: 384,000
- Training time: 46.2925 seconds

\[
Throughput = \frac{384000}{46.2925}
\]

\[
Throughput \approx 8295.09
\]

The model processed approximately:

**8,295 input tokens per second.**

### 6.2 Implementation

```python
def calculate_tokens_per_second(total_tokens, training_time):

    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
        raise TypeError("total_tokens must be an integer.")

    if isinstance(training_time, bool) or not isinstance(training_time, (int, float)):
        raise TypeError("training_time must be a number.")

    if isinstance(training_time, float) and not math.isfinite(training_time):
        raise ValueError("training_time must be finite.")

    if total_tokens < 0:
        raise ValueError("total_tokens cannot be negative.")

    if training_time <= 0:
        raise ValueError("training_time must be greater than zero.")

    tokens_per_second = total_tokens / training_time

    return tokens_per_second
```

A higher throughput indicates that more input tokens are processed per second under the measurement convention used.

However, throughput alone does not measure model quality.

---

## 7. Counting Model Parameters

Model parameters are the trainable numerical values learned during training.

A model with more parameters generally requires more memory and may involve more computation.

We use PyTorch's `numel()` method to count the elements in every parameter tensor.

### 7.1 Implementation

```python
def calculate_model_parameters(model):

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch nn.Module.")

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    return total_parameters
```

### 7.2 Why Does BPE Increase Model Parameters?

Our GPT model uses the vocabulary size in its token embedding and output projection layers.

When the vocabulary becomes larger, these layers become larger as well.

For example:

- Character vocabulary: 66 tokens for English.
- BPE vocabulary: 166 tokens for English.

The BPE model therefore has more parameters.

This is an expected architectural consequence of using a larger vocabulary.

---

## 8. Integrating Metrics into GPT Training

We integrated the new functions into:

`src/training/train_gpt.py`

The training script now records:

- Experiment name.
- Language.
- Tokenizer type.
- Training device.
- Batch size.
- Block size.
- Maximum iterations.
- Learning rate.
- Number of BPE merges.
- Actual completed training steps.
- Total input tokens.
- Training time.
- Tokens per second.
- Model parameters.
- Total runtime.
- Whether early stopping was triggered.

### 8.1 Actual Completed Training Steps

We count completed training steps after the optimizer update.

This ensures that the reported number of training steps reflects completed optimization steps rather than merely attempted iterations.

### 8.2 Preserving Existing Training History

We retained the existing training history structure:

```csv
iteration,train_loss,validation_loss,learning_rate
```

This avoids breaking existing analysis tools.

Training history and training metrics serve different purposes:

| File | Purpose |
|---|---|
| History CSV | Tracks model learning over time |
| Metrics CSV | Summarizes training performance |

---

## 9. Saving Training Metrics

Training metrics are saved separately from the training history.

The output filename follows this pattern:

```text
reports/{experiment_name}_metrics.csv
```

For example:

```text
reports/eng_char_3000_metrics.csv
```

An actual record from our experiment:

```csv
experiment_name,language,tokenizer,device,batch_size,block_size,max_iters,learning_rate,num_merges,training_steps,total_input_tokens,training_time_seconds,tokens_per_second,model_parameters,total_runtime_seconds,early_stopping_triggered
eng_char_3000,english,character,cpu,16,8,3000,0.001,0,3000,384000,46.292465699720196,8295.086342793813,9162,49.94227270002011,False
```

The values provide a reproducible record of the experiment configuration and its measured performance.

---

## 10. Designing Controlled Experiments

To compare Character and BPE tokenization fairly, we kept the main GPT training configuration identical.

Only the language and tokenizer type changed.

### 10.1 Shared Training Configuration

| Parameter | Value |
|---|---:|
| Batch Size | 16 |
| Block Size | 8 |
| Embedding Dimension | 12 |
| Attention Heads | 3 |
| Transformer Layers | 4 |
| Dropout | 0.1 |
| Maximum Iterations | 3000 |
| Learning Rate | 0.001 |
| Scheduler | Disabled |
| Early Stopping | Disabled |
| BPE Merges | 100 |
| Random Seed | 42 |

We disabled the scheduler and early stopping to keep the experiment configuration consistent.

The training script uses:

```python
torch.manual_seed(42)
```

### 10.2 Dataset Sizes

| Dataset | Character Tokens | BPE Tokens |
|---|---:|---:|
| English Training | 1,003,854 | 713,294 |
| Arabic Training | 6,188,688 | 4,531,300 |

These counts show how the tokenization strategies represent the same underlying text differently.

---

## 11. Running the Four Training Experiments

We trained four models.

### 11.1 English Character

```powershell
python -m src.training.train_gpt --name eng_char_3000 --language english --tokenizer character --max-iters 3000 --learning-rate 0.001 --disable-scheduler
```

### 11.2 English BPE

```powershell
python -m src.training.train_gpt --name eng_bpe_3000 --language english --tokenizer bpe --num-merges 100 --max-iters 3000 --learning-rate 0.001 --disable-scheduler
```

### 11.3 Arabic Character

```powershell
python -m src.training.train_gpt --name char_3000 --language arabic --tokenizer character --max-iters 3000 --learning-rate 0.001 --disable-scheduler
```

### 11.4 Arabic BPE

```powershell
python -m src.training.train_gpt --name bpe_3000 --language arabic --tokenizer bpe --num-merges 100 --max-iters 3000 --learning-rate 0.001 --disable-scheduler
```

All four experiments completed successfully.

---

## 12. Initial Benchmark: 100 Training Steps

Before performing the full experiments, we ran short benchmarks with 100 training steps.

| Experiment | Vocabulary | Parameters | Training Time | Throughput | Total Runtime |
|---|---:|---:|---:|---:|---:|
| ENG-CHAR | 66 | 9,162 | 2.54s | 5,039.06 | 4.86s |
| ENG-BPE | 166 | 11,662 | 1.47s | 8,730.50 | 15.16s |
| AR-CHAR | 657 | 23,937 | 1.55s | 8,251.20 | 4.03s |
| AR-BPE | 757 | 26,437 | 1.53s | 8,361.26 | 95.88s |

The benchmark illustrates that training time and total runtime can differ substantially.

In particular, AR-BPE had a much larger total runtime than its actual training time.

A short benchmark is useful for detecting execution problems and measuring initial performance, but it should not replace longer training experiments.

---

## 13. Full Training Results

All four experiments completed 3,000 training steps.

### 13.1 Training Performance

| Metric | ENG-CHAR | ENG-BPE | AR-CHAR | AR-BPE |
|---|---:|---:|---:|---:|
| Vocabulary | 66 | 166 | 657 | 757 |
| Parameters | 9,162 | 11,662 | 23,937 | 26,437 |
| Training Time | 46.29s | 45.80s | 46.25s | 47.32s |
| Throughput | 8,295.09 | 8,384.85 | 8,303.32 | 8,114.91 |
| Total Runtime | 49.94s | 61.79s | 50.92s | 145.10s |
| Input Tokens | 384,000 | 384,000 | 384,000 | 384,000 |

### 13.2 Training Time Analysis

The actual training times were very similar.

The fastest experiment was ENG-BPE at 45.80 seconds.

The slowest was AR-BPE at 47.32 seconds.

The difference was small.

Therefore, these experiments do not demonstrate a significant training-speed advantage for either tokenizer.

### 13.3 Total Runtime Analysis

Total runtime tells a different story.

AR-BPE required 145.10 seconds, considerably more than its 47.32 seconds of actual training.

The difference includes work outside the measured training loop, such as preprocessing, evaluation, and checkpoint operations.

This highlights why reporting training time alone is not sufficient when studying the complete workflow.

---

## 14. Comparing Validation Loss

The best validation results were:

| Metric | ENG-CHAR | ENG-BPE | AR-CHAR | AR-BPE |
|---|---:|---:|---:|---:|
| Best Validation Loss | 2.3904 | 3.1718 | 2.5360 | 3.4334 |
| Best Iteration | 3000 | 3000 | 2400 | 2900 |
| Final Training Loss | 2.4103 | 3.1797 | 2.5889 | 3.4451 |
| Final Validation Loss | 2.3904 | 3.1718 | 2.5929 | 3.4678 |

### 14.1 Why Are Best and Final Checkpoints Different?

The best checkpoint is saved when validation loss improves.

The final checkpoint represents the model after the last training step.

For AR-CHAR:

- Best validation loss: 2.5360.
- Best iteration: 2400.
- Final validation loss: 2.5929.

For AR-BPE:

- Best validation loss: 3.4334.
- Best iteration: 2900.
- Final validation loss: 3.4678.

This demonstrates why retaining the best checkpoint is useful.

### 14.2 Important: Loss Values Are Not Directly Comparable

We must be careful when comparing validation loss across different tokenizers.

Character tokenization and BPE represent text using different token units.

The cross-entropy loss is calculated per token, so the prediction problem changes when the tokenization strategy changes.

Therefore:

A lower token-level validation loss does not automatically mean that one tokenizer produces better text than another.

For a more meaningful comparison, we would need additional evaluation methods that account for the differences in tokenization.

---

## 15. Tokenization Efficiency

One of the main goals of BPE is reducing the number of tokens needed to represent text.

### 15.1 English

Character tokens:

1,003,854

BPE tokens:

713,294

Reduction:

\[
\frac{1,003,854 - 713,294}{1,003,854}
\times 100
\approx 28.9\%
\]

### 15.2 Arabic

Character tokens:

6,188,688

BPE tokens:

4,531,300

Reduction:

\[
\frac{6,188,688 - 4,531,300}{6,188,688}
\times 100
\approx 26.8\%
\]

### 15.3 Summary

| Language | Reduction |
|---|---:|
| English | ~29% |
| Arabic | ~26.8% |

BPE represents both datasets using fewer tokens.

However, reducing token count does not guarantee a proportional reduction in training time.

The vocabulary size, model architecture, sequence length, and preprocessing operations also affect performance.

---

## 16. Comparing Generated Text

After training, we evaluated all four models using generated text.

The comparison script is:

`experiments/compare_generated_text.py`

### 16.1 Generation Configuration

We used the following prompts:

English:

```python
[
    "ROMEO:",
    "JULIET:",
    "To be, or not to be"
]
```

Arabic:

```python
[
    "في"
]
```

Other settings:

| Parameter | Value |
|---|---:|
| Maximum Generated Characters | 300 |
| Random Seed | 42 |
| Sampling Strategies | Random, Greedy |

Each model generated samples using both strategies.

### 16.2 Number of Generated Samples

English models:

- Three prompts.
- Two sampling strategies.
- Six samples per model.

Arabic models:

- One prompt.
- Two sampling strategies.
- Two samples per model.

Total:

\[
12 + 4 = 16
\]

We saved the results in:

`reports/generated_text_comparison.json`

### 16.3 Generation Implementation Considerations

The comparison tool restores each tokenizer from its checkpoint.

It also verifies that the prompt can be encoded and decoded consistently.

The generation loop decodes only the newly generated token IDs, not the original prompt tokens.

This allows us to compare generated continuations independently.

We also limit the generated output to 300 decoded Python characters.

The maximum number of generated tokens is set to:

```python
MAX_GENERATION_TOKENS = MAX_NEW_CHARACTERS * 4
```

This provides enough generation steps for the character limit, although it does not imply that every tokenizer requires the same number of tokens to generate the same text length.

---

## 17. Evaluating Generated Text Quality

We created:

`experiments/evaluate_arabic_text_quality.py`

The tool evaluates generated text using several character-level metrics.

The final report is:

`reports/text_quality_comparison.csv`

### 17.1 Distinct-n

Distinct-n measures the proportion of unique character n-grams.

\[
Distinct_n =
\frac{Unique\ n\text{-}grams}
{Total\ n\text{-}grams}
\]

We calculate:

- Distinct-1.
- Distinct-2.
- Distinct-3.

Higher values indicate greater character n-gram diversity.

These are character-based metrics, not word-based metrics.

### 17.2 Repetition

Repetition measures the proportion of repeated character n-grams.

\[
Repetition_n = 1 - Distinct_n
\]

Higher values indicate more repeated patterns.

### 17.3 Character Entropy

We use Shannon entropy to measure the diversity of character distributions.

\[
H(X) = -\sum_{i=1}^{N} p(x_i)\log_2 p(x_i)
\]

Where:

- \(p(x_i)\) is the probability of character \(x_i\).
- \(N\) is the number of possible characters in the reference alphabet.

Higher entropy indicates a more diverse character distribution.

However, higher entropy does not necessarily mean better linguistic quality.

### 17.4 Normalized Entropy

To normalize entropy, we use:

\[
H_{normalized} =
\frac{H(X)}{\log_2(N)}
\]

Where \(N\) is the reference alphabet size.

This produces a value between zero and one when all observed characters belong to the reference alphabet and the alphabet size is greater than one.

Normalized entropy is useful for comparisons within the same language and reference alphabet.

It should not be interpreted as a direct quality score.

---

## 18. Reference Alphabet and Out-of-Alphabet Characters

An important part of our evaluation is defining the reference alphabet correctly.

We load the complete validation dataset and extract its unique characters after Unicode NFC normalization.

We do not build the reference alphabet from generated samples.

This avoids evaluation leakage.

### 18.1 Reference Alphabet Sizes

| Language | Reference Alphabet Size |
|---|---:|
| English | 61 |
| Arabic | 250 |

The reference alphabet is based on the complete validation text, not just the first 300 characters used for the displayed reference sample.

### 18.2 Out-of-Alphabet Characters

A generated character is considered out of alphabet if it does not exist in the corresponding validation alphabet.

We record:

- `out_of_alphabet_count`
- `out_of_alphabet_unique_chars`

If a generated sample contains any out-of-alphabet characters, its normalized entropy is reported as unavailable.

We do not silently add these characters to the reference alphabet.

### 18.3 Actual AR-BPE Finding

The AR-BPE Random Sampling output contained one out-of-alphabet character:

```text
ᠬ
```

Unicode information:

```text
Code Point: U+182C
Name: MONGOLIAN LETTER QA
```

The Greedy Sampling sample did not contain an out-of-alphabet character.

This is not a tokenizer implementation error.

The BPE vocabulary was learned from training text, and a token learned during training can contain a character that does not appear in the validation dataset.

The evaluator correctly identified this character as outside the reference alphabet.

---

## 19. Generated Text Evaluation Results

### 19.1 Reference Samples

| Metric | English Reference | Arabic Reference |
|---|---:|---:|
| Unique Characters | 45 | 40 |
| Alphabet Size | 61 | 250 |
| Distinct-1 | 0.1500 | 0.1333 |
| Distinct-2 | 0.5284 | 0.5318 |
| Distinct-3 | 0.6946 | 0.7685 |
| Repetition-2 | 0.4716 | 0.4682 |
| Repetition-3 | 0.3054 | 0.2315 |
| Character Entropy | 4.8800 | 4.4024 |
| Normalized Entropy | 0.8228 | 0.5527 |

These reference samples provide a baseline for interpreting generated samples.

They are the first 300 characters of the corresponding validation datasets.

### 19.2 Random Sampling

The main results were:

| Metric | ENG-CHAR | ENG-BPE | AR-CHAR | AR-BPE |
|---|---:|---:|---:|---:|
| Distinct-1 | 0.1233 | 0.1400 | 0.1300 | 0.1400 |
| Distinct-2 | 0.5786 | 0.5987 | 0.5786 | 0.6288 |
| Distinct-3 | 0.8993 | 0.8792 | 0.9161 | 0.8691 |
| Character Entropy | 4.3986 | 4.6257 | 4.3829 | 4.4798 |

The values shown are representative results from the recorded samples. English values vary slightly across the three prompts.

Observations:

- BPE achieved higher Distinct-1 in both languages.
- BPE achieved higher Distinct-2 in both languages.
- Character tokenization achieved higher Distinct-3 in both languages.
- BPE achieved higher character entropy in both languages.

These findings describe statistical differences in the generated character distributions.

They do not prove that BPE produces more coherent or grammatically correct text.

### 19.3 Greedy Sampling

Greedy sampling repeatedly chooses the token with the highest predicted probability.

Our experiments showed substantial repetition.

Representative results:

| Model | Repetition-2 |
|---|---:|
| ENG-CHAR | ~0.98 |
| ENG-BPE | ~0.96 |
| AR-CHAR | ~0.98 |
| AR-BPE | ~0.97 |

The corresponding normalized entropy values were also much lower than those observed with Random Sampling.

Examples:

| Model | Normalized Entropy |
|---|---:|
| ENG-CHAR | ~0.346 |
| ENG-BPE | ~0.398 |
| AR-CHAR | ~0.286 |
| AR-BPE | ~0.322 |

This demonstrates that Greedy Sampling can produce highly repetitive outputs.

Choosing the most probable token at every step does not guarantee diverse or natural text.

---

## 20. Interpreting the Experimental Results

We can now combine the results from training, tokenization, and text evaluation.

### 20.1 Tokenization Efficiency

BPE reduced the number of tokens needed to represent the datasets:

- English: approximately 29%.
- Arabic: approximately 26.8%.

This demonstrates the efficiency of subword tokenization in reducing sequence length.

### 20.2 Model Size

BPE increased the vocabulary size and the number of model parameters.

For English:

- Character: 9,162 parameters.
- BPE: 11,662 parameters.

For Arabic:

- Character: 23,937 parameters.
- BPE: 26,437 parameters.

Therefore, fewer tokens do not necessarily mean a smaller model.

### 20.3 Training Performance

The measured training times and throughput values were close across all four experiments.

We cannot conclude that BPE is inherently faster based on these measurements.

The experiments were performed using a small model and a short context length on CPU.

### 20.4 Validation Loss

Character models achieved lower token-level validation loss in these experiments.

However, the tokenization units differ, so this result cannot establish that Character tokenization produces better language modeling quality.

### 20.5 Generated Text Diversity

BPE achieved higher Distinct-1, Distinct-2, and character entropy in the Random Sampling comparisons.

Character models achieved higher Distinct-3.

These metrics capture different aspects of diversity and should be interpreted together.

### 20.6 Sampling Strategy

Greedy Sampling produced highly repetitive outputs across all four models.

Random Sampling produced more diverse outputs, although some generated text was malformed or linguistically incoherent.

Sampling strategy therefore has a significant influence on the apparent quality and diversity of generated text.

---

## 21. Important Limitations

Our experiments have several limitations.

### 21.1 Small GPT Architecture

We used:

- Embedding dimension: 12.
- Attention heads: 3.
- Transformer layers: 4.
- Block size: 8.

This is a deliberately small educational model.

The results should not be generalized to large language models.

### 21.2 Limited Training Steps

Each main experiment used 3,000 training steps.

Longer training might change the relative behavior of the models.

### 21.3 Short Context Length

A block size of 8 provides very limited context.

This restricts the model's ability to learn long-range relationships.

### 21.4 CPU-Based Experiments

The documented experiments were performed on CPU.

GPU performance may produce different throughput and runtime characteristics.

### 21.5 Token-Level Loss Comparisons

Character and BPE use different token units.

Their token-level cross-entropy losses are not directly comparable as measures of text quality.

### 21.6 Character-Level Evaluation

Distinct-n and entropy are calculated over characters.

They do not measure:

- Grammar.
- Semantic coherence.
- Factual correctness.
- Long-range consistency.
- Meaning preservation.

A model can achieve high character diversity while generating meaningless text.

### 21.7 Sampling Limitations

We compared Random and Greedy Sampling.

We did not perform a comprehensive comparison of temperature, top-k, and top-p sampling in this lesson.

### 21.8 Small Number of Samples

Our qualitative comparison used 16 generated samples.

This is useful for an educational experiment but insufficient for strong statistical conclusions.

---

## 22. Testing and Validation

We created:

`src/training/training_metrics.py`

And:

`tests/test_training_metrics.py`

### 22.1 Tokens Processed Tests

Tests cover:

- Normal calculations.
- One training step.
- Zero training steps.
- Invalid batch sizes.
- Invalid block sizes.
- Negative training steps.
- Invalid data types.
- Boolean values.

### 22.2 Elapsed Time Tests

Tests cover:

- Normal elapsed time.
- Integer inputs.
- Equal start and end values.
- Invalid data types.
- Negative values.
- End time earlier than start time.
- NaN values.
- Infinite values.

### 22.3 Throughput Tests

Tests cover:

- Normal throughput calculations.
- Decimal training times.
- Zero processed tokens.
- Negative token counts.
- Invalid training times.
- Invalid data types.
- NaN and Infinity.

### 22.4 Model Parameter Tests

Tests cover:

- A simple sequential PyTorch model.
- An empty model.
- A GPT model.
- Invalid model objects.

The GPT test uses:

```python
model = GPTLanguageModel(
    vocab_size=100,
    block_size=8,
    embedding_dim=12,
    num_heads=3,
    num_layers=4,
    dropout=0.1
)
```

Expected parameter count:

```python
10012
```

### 22.5 Full Test Suite

The complete project test suite passed:

```text
108 passed in 135.70s
```

This confirms that the new metrics functionality passed its tests and that the existing project tests remained successful at the time of this validation.

---

## 23. Final Results Summary

Our four main experiments produced the following findings:

| Finding | Result |
|---|---|
| English token reduction | ~29% |
| Arabic token reduction | ~26.8% |
| English Character parameters | 9,162 |
| English BPE parameters | 11,662 |
| Arabic Character parameters | 23,937 |
| Arabic BPE parameters | 26,437 |
| Training steps per experiment | 3,000 |
| Input tokens per experiment | 384,000 |
| Generated samples | 16 |
| Reference samples | 2 |
| Full test suite | 108 passed |

### Main Conclusions

1. BPE reduces the number of tokens required to represent text.
2. BPE increases vocabulary size and model parameters in our implementation.
3. Training throughput was similar across the four experiments.
4. Total runtime can differ significantly from actual training time.
5. Token-level validation loss should not be compared directly across different tokenization strategies.
6. Higher character diversity does not necessarily mean better linguistic quality.
7. Greedy Sampling can lead to severe repetition.
8. Evaluation should combine quantitative measurements with qualitative inspection.

The most important lesson is that no single metric can describe the complete performance of a language model.

A meaningful comparison must consider representation efficiency, model size, computational performance, and generated text quality together.

---

## 24. What We Achieved

In this lesson, we successfully:

- Implemented a reusable training metrics module.
- Added training time measurement.
- Added input token counting.
- Added tokens-per-second calculation.
- Added model parameter counting.
- Integrated metrics into GPT training.
- Saved metrics separately from training history.
- Ran four controlled experiments.
- Completed four 3,000-step training runs.
- Compared Character and BPE tokenization.
- Generated 16 text samples.
- Evaluated character diversity, repetition, and entropy.
- Detected and analyzed an out-of-alphabet Unicode character.
- Added unit tests for training metrics.
- Passed the complete test suite with 108 tests.

---

## 25. Next Steps

In the next lesson, we can build on the training and tokenization infrastructure developed so far.

Possible directions include:

- Improving tokenizer evaluation.
- Investigating context length and its influence on training.
- Comparing sampling strategies more systematically.
- Improving model generation quality.
- Exploring larger GPT configurations.

The next lesson will be selected after completing and committing this lesson.

**Lesson 16 — Training GPT with BPE: Completed implementation and experiments.**