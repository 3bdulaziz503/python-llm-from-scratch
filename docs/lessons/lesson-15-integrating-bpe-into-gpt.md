
# Lesson 15 — Integrating BPE into GPT

## 1. Learning Objectives

In this lesson, we integrate the Byte Pair Encoding (BPE) tokenizer implemented in Lesson 14 into our GPT training pipeline.

Previously, we implemented and tested two tokenization approaches independently:

- Character-Level Tokenization.
- Subword Tokenization using Byte Pair Encoding (BPE).

Now, we want GPT to work with either tokenizer without changing the model architecture.

By the end of this lesson, we should understand:

- How to integrate multiple tokenizers into one training pipeline.
- Why a tokenizer factory is useful.
- How to preserve backward compatibility with existing experiments.
- How to make the data-loading pipeline tokenizer-independent.
- How to configure the tokenizer through command-line arguments.
- Why tokenizer state must be saved inside model checkpoints.
- How to restore a tokenizer from a checkpoint.
- How to support both English and Arabic datasets.
- How to compare tokenization efficiency between Character and BPE.
- Why training loss values are not directly comparable across different tokenization methods.

The implementation continues to use our own Python tokenizer implementations rather than external packages.

---

## 2. Why Integrate BPE into GPT?

In Lesson 14, we implemented BPE and verified that it can learn frequent character combinations.

However, implementing a tokenizer independently is not enough.

A language model needs a complete tokenization pipeline:

1. Read the training dataset.
2. Build a tokenizer using the training text.
3. Convert training and validation text into token IDs.
4. Create batches of token IDs.
5. Train GPT using those IDs.
6. Save the model and tokenizer information.
7. Restore the model and tokenizer for text generation.

Before this lesson, our training pipeline depended directly on the Character Tokenizer.

This created a limitation: using BPE would require changing several parts of the training code.

We want to avoid that.

Instead, we will build a flexible pipeline that allows us to select the tokenizer without changing the GPT architecture.

### 2.1 The Main Design Goal

We want to support the following configurations:

| Language | Tokenizer |
|---|---|
| English | Character |
| English | BPE |
| Arabic | Character |
| Arabic | BPE |

The same GPT implementation should work with all four configurations.

### 2.2 Important Principle

The tokenizer determines how text is converted into token IDs.

GPT does not need to know whether a token represents:

- A single character.
- A combination of characters.
- A frequently occurring subword.

GPT only receives numerical token IDs.

This separation allows us to change the tokenizer without redesigning the Transformer architecture.

---

## 3. Introducing the Tokenizer Factory

We created a new module:

```text
src/
└── tokenizer/
    ├── character_tokenizer.py
    ├── bpe_tokenizer.py
    └── tokenizer_factory.py
```

The new file is responsible for creating and restoring tokenizers.

### 3.1 What Is a Factory?

A Factory is a design pattern that centralizes object creation.

Instead of creating different tokenizer classes throughout the project, we use one function:

```python
create_tokenizer(
    training_text,
    tokenizer_type="character",
    num_merges=100
)
```

The function decides which tokenizer implementation to instantiate.

Conceptually:

```text
                 Training Text
                       |
                       v
                Tokenizer Factory
                       |
              +--------+--------+
              |                 |
              v                 v
        Character             BPE
        Tokenizer          Tokenizer
              |                 |
              v                 v
         Token IDs          Token IDs
```

### 3.2 Creating a Character Tokenizer

When we select:

```python
tokenizer = create_tokenizer(
    training_text,
    tokenizer_type="character"
)
```

The factory creates a `CharacterTokenizer`.

This preserves the behavior of our previous training pipeline.

Character remains the default tokenizer.

### 3.3 Creating a BPE Tokenizer

When we select:

```python
tokenizer = create_tokenizer(
    training_text,
    tokenizer_type="bpe",
    num_merges=100
)
```

The factory creates a `BPETokenizer` and learns the requested number of merges.

The number of merges controls how many pair-merging operations the tokenizer performs.

A larger number of merges can produce a larger vocabulary, although the actual result depends on the training text and available pairs.

### 3.4 Why Keep Character as the Default?

Backward compatibility is important.

Existing commands and experiments should continue working without requiring users to specify a tokenizer.

Therefore:

```python
tokenizer_type="character"
```

is the default.

This means that older training workflows remain valid.

---

## 4. Saving and Restoring Tokenizer State

One of the most important parts of this lesson is checkpoint compatibility.

A model checkpoint must contain enough information to reconstruct the tokenizer that was used during training.

### 4.1 Why Is the Tokenizer State Important?

Consider this example:

```text
Original Text: hello
```

A Character Tokenizer might assign:

```text
h -> 1
e -> 2
l -> 3
o -> 4
```

A BPE Tokenizer may assign completely different IDs:

```text
h  -> 1
e  -> 2
l  -> 3
o  -> 4
he -> 5
ll -> 6
```

The exact IDs depend on the vocabulary construction process.

The GPT embedding layer learns representations associated with these IDs.

If we load the model but reconstruct a tokenizer with different token IDs, the model will receive incorrect inputs.

Therefore, we must preserve the exact tokenizer state.

### 4.2 tokenizer_to_checkpoint()

We implemented:

```python
tokenizer_to_checkpoint(tokenizer)
```

This function converts the tokenizer state into data that can be stored inside a model checkpoint.

For a Character Tokenizer, we preserve the vocabulary information needed to reconstruct its exact token-to-ID mapping.

For a BPE Tokenizer, we also preserve:

- The ordered token vocabulary.
- The merge operations.
- The number of merges.
- The unknown token information.

The ordering is important because token IDs must remain unchanged.

### 4.3 restore_tokenizer()

We also implemented:

```python
restore_tokenizer(checkpoint)
```

This function reconstructs the correct tokenizer from checkpoint data.

It supports:

1. New Character checkpoints.
2. New BPE checkpoints.
3. Legacy Character checkpoints created before this lesson.

The legacy support allows us to reuse existing experiments without retraining them.

### 4.4 Why Use Exact Token IDs?

The following relationship must remain true:

```text
Token ID during training
          =
Token ID during generation
```

For example, if the model learned that token ID 25 represents a particular BPE token, the restored tokenizer must assign that same token ID 25.

Otherwise, generation will not use the vocabulary the model learned.

### 4.5 Checkpoint Round-Trip Testing

We tested the following process:

```text
Original Tokenizer
       |
       v
Save Tokenizer State
       |
       v
Store in Checkpoint
       |
       v
Restore Tokenizer
       |
       v
Compare Original and Restored IDs
```

The round-trip tests verified that both Character and BPE tokenizers preserve their vocabulary and mappings.

We also tested restoration of an older Character checkpoint.

---

## 5. Updating the Data Loading Pipeline

The next step was integrating the factory into:

```text
src/data/batching.py
```

Previously, the dataset loader created a Character Tokenizer directly.

We changed the function signature to:

```python
load_datasets(
    language="english",
    tokenizer_type="character",
    num_merges=100
)
```

### 5.1 Selecting the Dataset

The function first selects the training and validation files according to the requested language.

For English:

```text
data/
├── train.txt
└── validation.txt
```

For Arabic:

```text
data/
├── arabic_train.txt
└── arabic_validation.txt
```

The actual filenames are selected by the data-loading implementation.

### 5.2 Building the Tokenizer

After loading the text, the function creates the tokenizer using the training text only.

Conceptually:

```python
tokenizer = create_tokenizer(
    train_text,
    tokenizer_type=tokenizer_type,
    num_merges=num_merges
)
```

This is important because the validation dataset must not influence vocabulary construction or BPE merge learning.

### 5.3 Encoding Both Datasets

After creating the tokenizer:

```python
train_data = tokenizer.encode(train_text)
val_data = tokenizer.encode(val_text)
```

Both datasets use the same tokenizer.

This ensures that training and validation token IDs follow the same vocabulary.

### 5.4 Returning the Tokenizer

The function now returns:

```python
return train_data, val_data, tokenizer
```

Previously, the training pipeline needed only the encoded datasets.

Now it also receives the tokenizer because it must save the tokenizer state inside the checkpoint.

### 5.5 The Updated Data Pipeline

```text
          Training Text
                |
                v
         Tokenizer Factory
                |
                v
        Selected Tokenizer
                |
         +------+------+
         |             |
         v             v
    Train Text    Validation Text
         |             |
         v             v
      Encode         Encode
         |             |
         v             v
     Train IDs     Validation IDs
         |
         v
       Batches
         |
         v
         GPT
```

The batching function itself remains responsible for creating input and target sequences.

Its core behavior does not depend on the tokenizer type.

---

## 6. Updating the GPT Training CLI

We updated:

```text
src/training/train_gpt.py
```

The training script now supports selecting the tokenizer through command-line arguments.

### 6.1 The --tokenizer Argument

We introduced:

```powershell
--tokenizer {character,bpe}
```

The default is:

```text
character
```

Examples:

Character:

```powershell
python -m src.training.train_gpt --tokenizer character
```

BPE:

```powershell
python -m src.training.train_gpt --tokenizer bpe
```

### 6.2 The --num-merges Argument

We also introduced:

```powershell
--num-merges
```

Its default value is 100.

Example:

```powershell
python -m src.training.train_gpt --tokenizer bpe --num-merges 100
```

This option controls the number of BPE merge operations.

The training script validates that the number of merges is not negative.

### 6.3 Language and Tokenizer Selection

We can now combine the existing language argument with the tokenizer argument.

English with Character:

```powershell
python -m src.training.train_gpt --language english --tokenizer character
```

English with BPE:

```powershell
python -m src.training.train_gpt --language english --tokenizer bpe --num-merges 100
```

Arabic with Character:

```powershell
python -m src.training.train_gpt --language arabic --tokenizer character
```

Arabic with BPE:

```powershell
python -m src.training.train_gpt --language arabic --tokenizer bpe --num-merges 100
```

All these configurations use the same GPT architecture.

### 6.4 Why Use Module Execution?

We continue running the training script using:

```powershell
python -m src.training.train_gpt
```

This allows Python to resolve project imports correctly from the repository root.

---

## 7. Saving Tokenizer Information in GPT Checkpoints

During training, we convert the tokenizer into checkpoint-compatible data:

```python
tokenizer_checkpoint_data = tokenizer_to_checkpoint(tokenizer)
```

We then include this information in the saved checkpoint.

The checkpoint also stores configuration information such as:

```text
tokenizer_type
num_merges
vocab_size
```

This makes it possible to identify the tokenizer configuration used by an experiment.

### 7.1 Why Save the Configuration?

Suppose we find an old checkpoint and want to generate text.

We need to know:

- Which tokenizer was used?
- What vocabulary size did the model use?
- Which token ID represents the unknown token?
- If BPE was used, which merge operations were learned?

The checkpoint contains the information needed to answer these questions.

### 7.2 Compatibility with Old Checkpoints

Older Character checkpoints do not contain the new tokenizer metadata.

Our restoration function handles this case by supporting the legacy checkpoint structure.

When the new tokenizer type is not specified, the restoration logic can identify the legacy Character format.

This allows us to keep using previous experiments.

---

## 8. Updating Arabic Generation and Comparison Tools

The training pipeline is only one part of the project.

Our generation and comparison tools must also restore the tokenizer correctly.

We updated:

```text
experiments/generate_arabic_text.py
experiments/compare_arabic_models.py
experiments/compare_sampling_strategies.py
```

### 8.1 Arabic Text Generation

The generation script now calls:

```python
tokenizer = restore_tokenizer(checkpoint)
```

It no longer assumes that every checkpoint uses Character Tokenization.

It also validates important information, including:

- Vocabulary size.
- Unknown token ID.
- Tokenizer type.
- Number of BPE merges when applicable.

### 8.2 Comparing Different Models

We updated the Arabic comparison tools to include the new BPE checkpoint.

The comparison now supports:

- Character Tokenizer with Block Size 8.
- Character Tokenizer with Block Size 32.
- BPE Tokenizer with 100 merges.

The comparison scripts restore the appropriate tokenizer for each checkpoint.

### 8.3 Comparing Sampling Strategies

We also retained the existing sampling strategies:

- Random sampling.
- Temperature sampling.
- Greedy sampling.
- Top-k sampling with k = 40.

Each strategy can now be tested with the different tokenizer configurations.

This separates two different concepts:

**Tokenization:** How text becomes token IDs.

**Sampling:** How the model selects the next token during generation.

Changing the tokenizer does not automatically change the sampling algorithm.

---

## 9. Training Smoke Tests

Before running long experiments, we performed short training runs to verify that the complete pipeline works.

A smoke test is a small experiment intended to detect integration errors.

It does not measure final model quality.

### 9.1 English with Character Tokenization

Command:

```powershell
python -m src.training.train_gpt --name lesson15_character_smoke --language english --tokenizer character --max-iters 1 --disable-scheduler
```

Observed configuration:

| Metric | Value |
|---|---:|
| Training tokens | 1,003,854 |
| Validation tokens | 111,540 |
| Vocabulary size | 66 |
| Unknown token ID | 65 |

Observed losses:

| Metric | Value |
|---|---:|
| Step 0 training loss | 4.2358 |
| Step 0 validation loss | 4.2323 |
| Final validation loss | 4.2538 |

The run completed and saved its checkpoint.

### 9.2 English with BPE

Command:

```powershell
python -m src.training.train_gpt --name lesson15_bpe_smoke --language english --tokenizer bpe --num-merges 100 --max-iters 1 --disable-scheduler
```

Observed configuration:

| Metric | Value |
|---|---:|
| Training tokens | 713,294 |
| Validation tokens | 80,523 |
| Vocabulary size | 166 |
| Unknown token ID | 14 |
| BPE merges | 100 |

Observed losses:

| Metric | Value |
|---|---:|
| Step 0 training loss | 5.3378 |
| Step 0 validation loss | 5.3885 |
| Final validation loss | 5.3357 |

The BPE training pipeline completed successfully.

### 9.3 Arabic with BPE

Command:

```powershell
python -m src.training.train_gpt --name lesson15_arabic_bpe_smoke --language arabic --tokenizer bpe --num-merges 100 --max-iters 1 --disable-scheduler
```

Observed configuration:

| Metric | Value |
|---|---:|
| Training tokens | 4,531,300 |
| Validation tokens | 502,912 |
| Vocabulary size | 757 |
| Unknown token ID | 29 |
| BPE merges | 100 |

Observed losses:

| Metric | Value |
|---|---:|
| Step 0 training loss | 6.7264 |
| Step 0 validation loss | 6.7181 |
| Final training loss | 6.6959 |
| Final validation loss | 6.7074 |

The Arabic BPE pipeline also completed successfully.

---

## 10. Comparing Tokenization Efficiency

One of the most useful observations from these experiments is the reduction in token count.

BPE can represent frequently occurring character combinations using fewer tokens.

### 10.1 English Token Count

| Tokenizer | Training Tokens |
|---|---:|
| Character | 1,003,854 |
| BPE (100 merges) | 713,294 |

The reduction is approximately:

```text
29.0%
```

### 10.2 Arabic Token Count

| Tokenizer | Training Tokens |
|---|---:|
| Character | 6,188,688 |
| BPE (100 merges) | 4,531,300 |

The reduction is approximately:

```text
26.8%
```

### 10.3 Why Does This Matter?

The Transformer processes sequences of token IDs.

Reducing the number of tokens can provide several advantages:

- More text can fit inside the same context window.
- Fewer token positions may be needed to represent the same text.
- The model may process a larger amount of original text within a fixed token budget.

However, these advantages do not guarantee better language-model quality.

The actual results depend on the tokenizer, model configuration, training data, and training procedure.

---

## 11. An Important Note About Comparing Loss Values

We must be careful when comparing Character and BPE training losses.

A Character Tokenizer and a BPE Tokenizer do not represent text using the same units.

For example:

```text
Character:
h | e | l | l | o
```

BPE might represent the same text as:

```text
he | ll | o
```

The model predicts different token sequences and uses different vocabulary sizes.

Therefore, the numerical loss values are not directly equivalent measures of performance across the two tokenizers.

A lower loss for one tokenizer does not automatically mean that it produces better text.

A fair comparison should consider:

1. Training convergence.
2. Validation behavior.
3. The amount of original text represented.
4. Generated text quality.
5. Repetition and diversity.
6. Whether generated text is coherent and readable.

We should also train models for sufficiently comparable experimental budgets before drawing conclusions about quality.

---

## 12. Understanding the Smoke Test Generation Results

We tested the updated generation and comparison scripts using the new Arabic BPE checkpoint.

The scripts successfully:

- Loaded the checkpoint.
- Restored the BPE tokenizer.
- Reconstructed its vocabulary and merge operations.
- Validated the vocabulary configuration.
- Generated token sequences.
- Decoded the generated sequences into text.

However, the Arabic BPE smoke checkpoint was trained for only one iteration.

Its generated output contained multilingual-looking characters and noisy text.

This is expected from such a short training run.

It does not indicate that tokenizer restoration failed.

We must distinguish between two types of correctness:

**Integration correctness**

The tokenizer and model load correctly, token IDs are consistent, and generation executes.

**Language-model quality**

The generated text is coherent, readable, and resembles the training distribution.

Our smoke tests verified integration correctness, not final generation quality.

---

## 13. Testing and Validation

We added tests for the tokenizer factory and expanded the batching tests.

### 13.1 Tokenizer Factory Tests

File:

```text
tests/test_tokenizer_factory.py
```

The tests cover:

- Character checkpoint round-trip.
- BPE checkpoint round-trip.
- Legacy Character checkpoint restoration.
- Unsupported tokenizer types.
- Missing BPE merge information.

### 13.2 Batching Tests

File:

```text
tests/test_batching.py
```

The tests cover:

- English datasets with Character.
- Arabic datasets with Character.
- English datasets with BPE.
- Arabic datasets with BPE.
- Batch tensor shapes.
- Correct input and target shifting.

### 13.3 Full Test Suite

We ran:

```powershell
python -m pytest -v
```

Final result:

```text
collected 54 items

54 passed in 111.11s
```

All 54 tests passed.

This includes the existing GPT, Transformer, attention, tokenizer, and batching tests.

The successful full test suite confirms that integrating BPE did not break the existing project components.

---

## 14. Important Limitations

Our implementation is educational and intentionally simpler than production tokenizers.

### 14.1 Character-Based BPE

Our BPE implementation operates on Unicode characters.

It is not a byte-level BPE implementation.

Production tokenizers may use more advanced preprocessing and byte-level representations.

### 14.2 Whitespace Boundaries

Our implementation respects whitespace boundaries when learning and applying merges.

This is a design choice in our educational implementation.

### 14.3 Unknown Tokens

The tokenizer uses an `<UNK>` token for characters that are not represented in its vocabulary.

This can cause information loss when encoding unseen characters.

### 14.4 Vocabulary Size

Increasing the number of BPE merges generally allows the tokenizer to learn more combinations.

However, more merges do not necessarily mean better model performance.

We should evaluate different merge counts experimentally.

### 14.5 Checkpoint Security

Our checkpoints contain Python data structures used to restore tokenizer state.

When loading checkpoints with `torch.load(..., weights_only=False)`, only load trusted checkpoint files.

Do not load arbitrary checkpoint files from unknown sources.

---

## 15. What We Achieved

In this lesson, we successfully integrated BPE into the GPT training and generation pipeline.

The project now supports:

- Character Tokenization.
- BPE Tokenization.
- English training.
- Arabic training.
- Configurable BPE merge counts.
- Tokenizer state persistence.
- Exact tokenizer restoration.
- Legacy Character checkpoint compatibility.
- Arabic generation using both tokenizer types.
- Comparison of models and sampling strategies.

Most importantly, the GPT architecture itself did not need to change.

We changed the data and tokenization pipeline while keeping the model independent of the tokenizer implementation.

This is an important software design principle:

**Keep components independent through clear interfaces.**

Our tokenizer factory and common encoding interface make it possible to introduce additional tokenization methods in the future without redesigning the entire training pipeline.

---

## 16. Next Steps

With Character and BPE integrated, we can move toward more advanced language-model experiments.

Potential future directions include:

- Comparing different BPE merge counts.
- Running longer and more controlled Character vs BPE training experiments.
- Evaluating generation quality across tokenizers.
- Measuring training speed and memory usage.
- Exploring more advanced tokenization algorithms.
- Improving unknown-token handling.

The next lesson will build on the tokenizer and training infrastructure developed so far.