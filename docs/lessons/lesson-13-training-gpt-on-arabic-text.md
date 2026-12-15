# Lesson 13: Training GPT on Arabic Text

## 1. Lesson Objectives

In this lesson, we learned how to:

- Adapt the existing GPT training pipeline to support Arabic and English datasets.
- Load datasets according to the selected language.
- Build a character-level tokenizer from the training data.
- Handle unknown characters using an UNK token.
- Adapt the GPT vocabulary size to the selected language.
- Save tokenizer information inside model checkpoints.
- Train GPT on Arabic text.
- Compare different context window sizes.
- Compare Random, Temperature, Greedy, and Top-k Sampling.
- Evaluate generated Arabic text using quantitative metrics.
- Calculate Character Entropy and Normalized Entropy.
- Understand the limitations of character-level evaluation metrics.

---

## 2. Arabic Dataset Preparation

Before training GPT on Arabic text, we needed a suitable Arabic dataset.

Our project already contained the following processed files:

```text
data/processed/arabic_train.txt
data/processed/arabic_validation.txt
```

The dataset was divided into training and validation sets.

### 2.1 Dataset Statistics

The Arabic training dataset contained:

| Property | Value |
|---|---:|
| Training characters | 6,188,688 |
| Validation characters | 687,632 |
| Unique training characters | 656 |
| Vocabulary size including UNK | 657 |

The tokenizer was built using the training text only.

This is important because validation data should not influence the vocabulary construction process.

### 2.2 Character Distribution

We also inspected the character distribution in the Arabic training dataset.

| Character Category | Count | Percentage |
|---|---:|---:|
| Arabic | 4,957,755 | 80.11% |
| Whitespace | 1,036,820 | 16.75% |
| Numbers | 88,417 | 1.43% |
| Punctuation | 81,235 | 1.31% |
| Latin | 22,591 | 0.37% |
| CJK | 473 | 0.01% |
| Other | 428 | 0.01% |
| Symbols | 350 | 0.01% |
| Greek | 259 | - |
| Cyrillic | 146 | - |
| Japanese | 103 | - |
| Hebrew | 66 | - |
| Hangul | 45 | - |

The category percentages above are rounded, and the small categories are individually less than 0.01%.

### 2.3 Dataset Analysis

The majority of the training characters were Arabic characters and whitespace.

We also found a small number of characters belonging to other writing systems.

We decided not to remove rare characters arbitrarily.

Rare characters can still be legitimate parts of a dataset, and removing them without understanding their origin could destroy useful information.

The important lesson is that dataset inspection should come before aggressive cleaning.

---

## 3. Supporting Multiple Languages in the Data Pipeline

Previously, our batching module loaded only the English dataset.

We modified:

`src/data/batching.py`

The dataset loading function now accepts a language argument:

```python
def load_datasets(language="english"):
```

### 3.1 Dataset Path Selection

We introduced a dictionary containing the paths for both languages:

```python
dataset_paths = {
    "english": {
        "train": PROJECT_ROOT / "data" / "processed" / "train.txt",
        "validation": PROJECT_ROOT / "data" / "processed" / "validation.txt"
    },
    "arabic": {
        "train": PROJECT_ROOT / "data" / "processed" / "arabic_train.txt",
        "validation": PROJECT_ROOT / "data" / "processed" / "arabic_validation.txt"
    }
}
```

The selected language determines which files are loaded.

We also added language validation:

```python
if language not in dataset_paths:
    raise ValueError(
        f"Unsupported language: {language}. "
        "Choose 'english' or 'arabic'."
    )
```

This prevents unsupported language values from being used.

### 3.2 Creating the Tokenizer

Instead of using the previous fixed English tokenizer, we now create a tokenizer from the selected training text:

```python
tokenizer = CharacterTokenizer(train_text)
```

The tokenizer builds its vocabulary from the training data.

We then encode both datasets:

```python
train_data = torch.tensor(
    tokenizer.encode(train_text),
    dtype=torch.long
)

val_data = torch.tensor(
    tokenizer.encode(validation_text),
    dtype=torch.long
)
```

The function now returns three values:

```python
return train_data, val_data, tokenizer
```

The returned tokenizer is important because the model and later generation experiments must use exactly the same vocabulary.

### 3.3 Unknown Characters

Our `CharacterTokenizer` supports an Unknown token:

```text
<UNK>
```

This token is used when a character appears in the validation text but does not exist in the training vocabulary.

For the Arabic tokenizer:

```text
Vocabulary Size = 657
UNK Token ID = 656
```

This allows the tokenizer to handle previously unseen characters without failing.

---

## 4. Updating the GPT Training Pipeline

We modified:

`src/training/train_gpt.py`

The training script now supports both languages.

### 4.1 Command-Line Arguments

We added three important arguments.

#### Language

```powershell
--language arabic
```

Available values:

```text
english
arabic
```

The default is English.

#### Block Size

```powershell
--block-size 32
```

This controls the context length used by GPT.

The default remains 8.

#### Maximum Iterations

```powershell
--max-iters 1000
```

This controls the maximum number of training iterations.

The script validates that the learning rate, block size, maximum iterations, and enabled scheduler configuration use valid positive values.

### 4.2 Dynamic Vocabulary Size

Previously, the training script imported a fixed English vocabulary size.

That approach was not suitable for multiple languages because Arabic and English have different vocabularies.

We now obtain the vocabulary size from the selected tokenizer:

```python
train_data, val_data, tokenizer = load_datasets(
    language=language
)

vocab_size = tokenizer.vocab_size
```

This ensures that the GPT output layer uses the correct vocabulary size.

### 4.3 Model Configuration

Our model configuration for the Arabic experiments was:

| Parameter | Value |
|---|---:|
| Batch Size | 16 |
| Block Size | 8 or 32 |
| Embedding Dimension | 12 |
| Number of Attention Heads | 3 |
| Number of Transformer Layers | 4 |
| Dropout | 0.1 |
| Learning Rate | 0.001 |
| Evaluation Interval | 100 |
| Evaluation Iterations | 10 |

We kept the architecture small to make the experiments practical on our CPU environment.

### 4.4 Keeping Experiment Files Separate

We needed to protect the existing English experiment records.

We therefore introduced a language-dependent file prefix:

```python
if language == "arabic":
    file_prefix = f"arabic_{experiment_name}"
else:
    file_prefix = experiment_name
```

For example:

```text
English:
checkpoints/experiment_name_best.pt
reports/experiment_name.csv

Arabic:
checkpoints/arabic_experiment_name_best.pt
reports/arabic_experiment_name.csv
```

This prevents Arabic experiments from overwriting English experiment results.

---

## 5. Saving Tokenizer Information in Checkpoints

A model checkpoint must contain more than its model weights.

When we load a trained model later, we need to reconstruct the exact tokenizer used during training.

We therefore added the following information to the checkpoint:

```python
"language": language,
"tokenizer_vocabulary": list(tokenizer.vocabulary),
"unk_token": tokenizer.unk_token,
"unk_token_id": tokenizer.unk_token_id,
```

We also store the model configuration, including:

- Vocabulary size.
- Batch size.
- Block size.
- Embedding dimension.
- Number of attention heads.
- Number of Transformer layers.
- Dropout.
- Language.

### Why Is This Important?

Suppose a model was trained with a vocabulary of 657 tokens.

If we load that model using a different tokenizer with a different character-to-ID mapping, the generated output will be incorrect.

The model's token IDs must always correspond to the tokenizer's original vocabulary.

Saving tokenizer information makes it possible to reconstruct the correct mapping later.

---

## 6. Training the Arabic Baseline Model

Our first Arabic experiment used a context window of 8 characters.

We ran:

```powershell
python -m src.training.train_gpt --language arabic --name arabic_baseline --max-iters 1000 --learning-rate 0.001 --disable-scheduler
```

We disabled the learning rate scheduler to keep the initial experiment straightforward.

Early stopping was also disabled, allowing the complete scheduled training run to finish.

### 6.1 Training Configuration

| Parameter | Value |
|---|---:|
| Language | Arabic |
| Vocabulary Size | 657 |
| Batch Size | 16 |
| Block Size | 8 |
| Embedding Dimension | 12 |
| Attention Heads | 3 |
| Transformer Layers | 4 |
| Dropout | 0.1 |
| Learning Rate | 0.001 |
| Maximum Iterations | 1000 |
| Scheduler | Disabled |
| Early Stopping | Disabled |

### 6.2 Training History

The following table shows the recorded training and validation losses.

| Iteration | Train Loss | Validation Loss |
|---:|---:|---:|
| 0 | 6.5495 | 6.5460 |
| 100 | 4.0215 | 4.0335 |
| 200 | 3.2966 | 3.2173 |
| 300 | 3.0590 | 3.1264 |
| 400 | 3.0021 | 3.1980 |
| 500 | 2.8744 | 2.9413 |
| 600 | 2.9543 | 2.9157 |
| 700 | 2.8249 | 2.8337 |
| 800 | 2.8007 | 2.9063 |
| 900 | 2.7882 | 2.7568 |
| 1000 | 2.7760 | 2.9218 |

### 6.3 Results

The best validation loss was:

```text
Best Validation Loss = 2.7568
Best Iteration = 900
```

The final validation loss was:

```text
Final Validation Loss = 2.9218
```

The best checkpoint was therefore saved from the iteration with the lowest validation loss, rather than simply selecting the final iteration.

Checkpoint:

```text
checkpoints/arabic_arabic_baseline_best.pt
```

Training history:

```text
reports/arabic_arabic_baseline.csv
```

### 6.4 Analysis

Training loss generally decreased during training.

Validation loss also improved overall, but it fluctuated between evaluation points.

The validation loss at iteration 1000 was higher than the best recorded validation loss at iteration 900.

This demonstrates why we should preserve the best validation checkpoint.

Completing all scheduled iterations does not mean that the final checkpoint must be the best checkpoint.

---

## 7. Comparing Different Context Window Sizes

We wanted to investigate whether increasing the context window would improve Arabic text modeling.

We therefore conducted a second experiment using a block size of 32.

We ran:

```powershell
python -m src.training.train_gpt --language arabic --name arabic_block32 --block-size 32 --max-iters 1000 --learning-rate 0.001 --disable-scheduler
```

All other training settings remained unchanged.

### 7.1 Block Size 32 Training History

| Iteration | Train Loss | Validation Loss |
|---:|---:|---:|
| 0 | 6.6722 | 6.6706 |
| 100 | 4.0970 | 4.0804 |
| 200 | 3.3023 | 3.2968 |
| 300 | 3.1564 | 3.1408 |
| 400 | 3.0655 | 3.1173 |
| 500 | 3.0125 | 3.0238 |
| 600 | 2.9290 | 2.8968 |
| 700 | 2.8716 | 2.9106 |
| 800 | 2.8621 | 2.8538 |
| 900 | 2.8413 | 2.9202 |
| 1000 | 2.8464 | 2.8010 |

### 7.2 Comparing the Results

| Metric | Block Size 8 | Block Size 32 |
|---|---:|---:|
| Best Validation Loss | 2.7568 | 2.8010 |
| Best Iteration | 900 | 1000 |
| Final Train Loss | 2.7760 | 2.8464 |
| Final Validation Loss | 2.9218 | 2.8010 |

Block Size 8 achieved a slightly lower best validation loss.

The difference was approximately:

```text
2.8010 - 2.7568 = 0.0442
```

### 7.3 Analysis

Increasing the context window from 8 to 32 did not automatically improve the validation result.

A larger context window allows the model to consider more previous characters, but it also changes the training problem and the amount of computation required.

The results do not prove that Block Size 8 is universally better.

They show only that, under these particular experiment settings and runs, Block Size 8 achieved a lower best validation loss.

More controlled experiments with multiple random seeds would be needed for a stronger conclusion.

---

## 8. Generating Arabic Text

We created:

`experiments/generate_arabic_text.py`

The script loads an Arabic checkpoint and reconstructs the tokenizer using the saved vocabulary.

It then:

1. Loads the checkpoint.
2. Reads the saved tokenizer vocabulary.
3. Reconstructs the character-to-ID mapping.
4. Validates the vocabulary information.
5. Reconstructs the GPT model using the saved configuration.
6. Loads the trained model weights.
7. Generates Arabic text from a prompt.

Our initial prompt was:

```text
في
```

We generated 100 new tokens in the initial generation test.

### 8.1 Observations

The initial generated output contained incoherent character sequences and some unexpected Unicode characters.

This did not necessarily indicate a tokenizer compatibility problem.

The model was small and had received relatively limited training.

A character-level model must learn which characters commonly occur together and how they form words and sentences.

It also needs enough context and training capacity to learn meaningful language patterns.

We therefore continued with systematic comparisons instead of judging the model from a single generation.

---

## 9. Comparing Arabic Model Outputs

We created:

`experiments/compare_arabic_models.py`

The script compares the two Arabic checkpoints:

```text
arabic_arabic_baseline_best.pt
arabic_arabic_block32_best.pt
```

Both models were tested using:

```text
Prompt: في
New Tokens: 300
Random Seed: 42
```

The comparison report was saved to:

```text
reports/arabic_model_comparison.txt
```

### Observations

Both models generated text that was largely incoherent.

The experiment helped us compare the actual generation behavior of the two context window configurations.

However, the results did not establish that either model had learned Arabic language structure sufficiently well.

We also learned that a checkpoint with a lower validation loss does not necessarily produce clearly readable text in a short generation sample.

Predictive performance and linguistic quality are related, but they are not identical.

---

## 10. Comparing Sampling Strategies

We wanted to understand whether different sampling strategies could improve the generated Arabic text.

We created:

`experiments/compare_sampling_strategies.py`

We tested four strategies.

### 10.1 Random Sampling

Random Sampling selects the next character according to the predicted probability distribution.

```python
next_token = torch.multinomial(
    probabilities,
    num_samples=1
)
```

This introduces variation into generation.

However, random selection does not guarantee that the selected character will produce a meaningful word or sentence.

### 10.2 Temperature Sampling

Temperature modifies the logits before applying Softmax:

```python
scaled_logits = logits / temperature

probabilities = torch.softmax(
    scaled_logits,
    dim=-1
)
```

The experiment used:

```text
Temperature = 0.8
```

A lower temperature produces a more concentrated probability distribution.

This makes higher-probability characters more dominant.

### 10.3 Greedy Sampling

Greedy Sampling always selects the character with the highest predicted probability:

```python
next_token = torch.argmax(
    probabilities,
    dim=-1
)
```

This is deterministic for a fixed model and context.

However, it can produce repetitive sequences because it repeatedly selects locally probable characters.

### 10.4 Top-k Sampling

Top-k Sampling restricts the candidate tokens to those with the highest logits.

Our experiment used:

```text
Top-k = 40
```

The implementation masks logits outside the selected candidate set before applying Softmax.

The remaining probabilities are then used for sampling.

Top-k reduces the candidate set, but it does not guarantee linguistic coherence.

### 10.5 Experimental Setup

Both Arabic checkpoints were tested using:

| Setting | Value |
|---|---|
| Prompt | في |
| New Tokens | 300 |
| Random Seed | 42 |
| Random Sampling | Enabled |
| Temperature | 0.8 |
| Greedy Sampling | Enabled |
| Top-k | 40 |

The report was saved to:

```text
reports/arabic_sampling_comparison.txt
```

### 10.6 Observations

The main observations were:

- Random Sampling produced varied character sequences, but the text remained largely incoherent.
- Temperature Sampling changed the distribution and reduced some variation compared with ordinary random sampling.
- Greedy Sampling produced severe repetition.
- Top-k Sampling produced varied output but did not solve the underlying language modeling limitations.

Examples of repetitive Greedy output included patterns such as:

```text
في الالا اللن الن الن...
```

and:

```text
في الم الالمالالمالم...
```

### Main Conclusion

Sampling strategies control how the model selects the next token.

They do not create linguistic knowledge that the model has not learned during training.

A different sampling strategy may change the appearance of generated text without solving the underlying quality problem.

---

## 11. Evaluating Arabic Text Quality

We wanted to move beyond simply reading generated samples.

We therefore created:

`experiments/evaluate_arabic_text_quality.py`

The script evaluates the generated samples from:

```text
reports/arabic_sampling_comparison.txt
```

It also evaluates a reference sample taken from the Arabic validation dataset.

The output is saved to:

```text
reports/arabic_text_quality.csv
```

The evaluation includes:

- Total characters.
- Unique characters.
- Distinct-1.
- Distinct-2.
- Distinct-3.
- Repetition-2.
- Repetition-3.
- Character category counts and ratios.
- Character Entropy.
- Normalized Entropy.

### 11.1 Distinct-n

Distinct-n measures the proportion of unique n-grams in a text.

For character-level evaluation:

- Distinct-1 measures unique individual characters.
- Distinct-2 measures unique sequences of two characters.
- Distinct-3 measures unique sequences of three characters.

The general formula is:

\[
Distinct\text{-}n =
\frac{\text{Number of unique n-grams}}
{\text{Total number of n-grams}}
\]

A higher value indicates greater variation in the corresponding character sequences.

For example, consider:

```text
ababab
```

Its character bigrams are:

```text
ab, ba, ab, ba, ab
```

There are two unique bigrams out of five total bigrams.

Therefore:

\[
Distinct\text{-}2 = \frac{2}{5} = 0.4
\]

### 11.2 Repetition Metrics

We also measured repeated bigrams and trigrams.

The general formula is:

\[
Repetition\text{-}n =
\frac{\text{Total n-grams} - \text{Unique n-grams}}
{\text{Total n-grams}}
\]

For the same n-gram definition:

\[
Repetition\text{-}n = 1 - Distinct\text{-}n
\]

Therefore, Distinct-n and Repetition-n are complementary measurements.

### 11.3 Character Distribution

The script also measures the distribution of character categories:

- Arabic.
- Latin.
- Numbers.
- Punctuation.
- Whitespace.
- Other.

This helps us understand which character categories appear in generated samples.

However, the percentage of Arabic characters alone cannot establish that a text is meaningful.

A text can contain almost entirely Arabic characters and still be repetitive or incoherent.

---

## 12. Character Entropy

One of the important additions to our evaluation script was Character Entropy.

Entropy measures uncertainty or diversity in a probability distribution.

For text, we can use the frequency of each character to construct a probability distribution.

### 12.1 Entropy Formula

The Shannon Entropy formula is:

\[
H(X) = -\sum_i p_i \log_2(p_i)
\]

Where:

- \(p_i\) is the probability of character \(i\).
- The sum includes all unique characters.
- The logarithm uses base 2.
- Entropy is measured in bits.

We estimate each character probability using its frequency:

\[
p_i =
\frac{\text{Frequency of character } i}
{\text{Total number of characters}}
\]

### 12.2 Example: One Repeated Character

Consider:

```text
aaaaaa
```

The only character has probability:

\[
p(a) = 1
\]

Therefore:

\[
H(X) = -1 \times \log_2(1)
\]

\[
H(X) = 0
\]

The text has zero character entropy because there is no uncertainty about which character will appear.

### 12.3 Example: Two Equally Frequent Characters

Consider:

```text
abab
```

The probabilities are:

\[
p(a) = 0.5
\]

\[
p(b) = 0.5
\]

Therefore:

\[
H(X) =
-0.5\log_2(0.5)
-0.5\log_2(0.5)
\]

\[
H(X) = 1 \text{ bit}
\]

The two characters are equally frequent, so the entropy is higher.

### 12.4 Calculating Entropy in Python

We implemented Character Entropy using a frequency counter:

```python
from collections import Counter
import math

def calculate_character_entropy(text):

    if not text:
        return 0.0

    frequencies = Counter(text)
    total_chars = len(text)

    entropy = 0.0

    for count in frequencies.values():

        probability = count / total_chars

        entropy -= probability * math.log2(probability)

    return entropy
```

This calculates the entropy of the character distribution.

### 12.5 Normalized Entropy

Raw entropy depends partly on the number of unique characters.

To make entropy easier to interpret relative to the number of unique characters, we also calculated Normalized Entropy.

The formula is:

\[
H_{normalized} =
\frac{H(X)}{\log_2(N)}
\]

Where:

- \(H(X)\) is the raw character entropy.
- \(N\) is the number of unique characters.

For a text containing only one unique character, normalized entropy is defined as zero in our implementation.

For an empty text, it is also defined as zero.

Normalized entropy is useful for comparing how evenly the observed characters are distributed relative to the number of unique characters.

However, it must not be interpreted independently of raw entropy and unique character count.

---

## 13. Arabic Text Quality Results

The evaluation script processed eight generated samples and one reference sample.

The following table shows the entropy results.

| Model | Strategy | Character Entropy | Normalized Entropy |
|---|---|---:|---:|
| Reference | Validation Text | 4.4078 | 0.8282 |
| Block 8 | Random | 4.2694 | 0.8078 |
| Block 8 | Temperature 0.8 | 3.9754 | 0.7881 |
| Block 8 | Greedy | 2.0506 | 0.7933 |
| Block 8 | Top-k 40 | 4.1559 | 0.8312 |
| Block 32 | Random | 4.3361 | 0.7991 |
| Block 32 | Temperature 0.8 | 3.9941 | 0.7787 |
| Block 32 | Greedy | 1.2659 | 0.4897 |
| Block 32 | Top-k 40 | 4.1973 | 0.8119 |

### 13.1 Greedy Sampling

Greedy Sampling produced the lowest raw entropy for both models.

Block 32 Greedy Sampling achieved:

```text
Character Entropy = 1.2659
Normalized Entropy = 0.4897
```

The generated output also showed severe repetition.

The results support our earlier observation that Greedy Sampling can become trapped in repetitive character patterns.

### 13.2 Random Sampling

Random Sampling produced relatively high entropy for both models.

Block 32 Random Sampling achieved:

```text
Character Entropy = 4.3361
Normalized Entropy = 0.7991
```

This indicates a relatively varied character distribution.

However, the generated text was still largely incoherent.

High entropy does not mean that the model has learned correct Arabic grammar or meaningful sentences.

### 13.3 Temperature Sampling

Temperature Sampling at 0.8 produced lower entropy than ordinary Random Sampling in both experiments.

This is consistent with the idea that lowering temperature makes the probability distribution more concentrated.

The generated text still did not demonstrate sufficient linguistic coherence.

### 13.4 Top-k Sampling

Top-k Sampling produced relatively high character entropy.

For Block 8:

```text
Character Entropy = 4.1559
Normalized Entropy = 0.8312
```

The normalized entropy was higher than the reference sample's normalized entropy.

This does not mean the generated text was better than the reference.

It only means the observed character frequencies were more evenly distributed relative to the number of unique characters.

### 13.5 Important Entropy Limitation

Raw entropy and normalized entropy measure different aspects of the character distribution.

For example, Block 8 Greedy achieved:

```text
Character Entropy = 2.0506
Normalized Entropy = 0.7933
```

Although its raw entropy was low, its normalized entropy was relatively high.

This happened because the generated sample used only a small number of unique characters, and their frequencies were comparatively balanced.

Therefore, normalized entropy should always be interpreted together with:

- Raw entropy.
- Number of unique characters.
- Distinct-n metrics.
- Repetition metrics.
- Actual generated text.

Entropy measures character frequency distribution, not word meaning, grammar, or semantic coherence.

---

## 14. Comparing Character-Level Metrics

The experiments demonstrated that different metrics describe different properties.

| Metric | What It Measures |
|---|---|
| Distinct-1 | Variation among individual characters |
| Distinct-2 | Variation among character pairs |
| Distinct-3 | Variation among character triples |
| Repetition-2 | Repeated character pairs |
| Repetition-3 | Repeated character triples |
| Character Entropy | Uncertainty in the character frequency distribution |
| Normalized Entropy | Entropy relative to the number of unique characters |
| Character Distribution | Proportions of different character categories |

### 14.1 Why We Need Multiple Metrics

Consider two generated texts.

One may contain many different characters but produce meaningless sequences.

Another may use fewer characters but form more recognizable patterns.

A single diversity metric cannot reliably determine which text is linguistically better.

For this reason, we combine several numerical metrics with direct inspection of generated text.

---

## 15. Human Evaluation and Experimental Limitations

Although we now have several quantitative measurements, human evaluation remains necessary.

When inspecting Arabic generated text, useful questions include:

1. Are recognizable Arabic words being generated?
2. Are character sequences readable?
3. Are words formed correctly?
4. Does the text contain excessive repetition?
5. Do sentences appear grammatically reasonable?
6. Does the text maintain a meaningful context?

### Important Experimental Limitations

Our experiments have several limitations:

- The GPT architecture is deliberately small.
- The model was trained for 1000 iterations in the main comparisons.
- The context windows were limited to 8 and 32 characters.
- The generation experiments used a fixed random seed.
- Each sampling condition was represented by a single generated sample.
- The reference sample was taken from the beginning of the validation text.
- The generated samples and reference text do not contain identical content.
- The evaluation metrics operate at the character level.
- Character-level metrics do not measure semantic quality or grammar.
- A high Arabic character ratio does not guarantee readable Arabic.
- Higher entropy does not guarantee meaningful text.
- A lower validation loss does not guarantee better-looking generated samples.

These results are exploratory comparisons, not definitive statistical evidence.

More training, larger models, multiple independent runs, and human evaluation would provide stronger conclusions.

---

## 16. Files and Experiment Records

### Modified Source Files

The following existing files were updated:

- `src/data/batching.py`
- `src/training/train_gpt.py`

### New Experiment Scripts

The following experiment scripts were created:

- `experiments/generate_arabic_text.py`
- `experiments/compare_arabic_models.py`
- `experiments/compare_sampling_strategies.py`
- `experiments/evaluate_arabic_text_quality.py`

### Main Training Records

```text
reports/arabic_arabic_baseline.csv
reports/arabic_arabic_block32.csv
```

### Generation and Evaluation Reports

```text
reports/arabic_model_comparison.txt
reports/arabic_sampling_comparison.txt
reports/arabic_text_quality.csv
```

### Checkpoints

The main checkpoints are:

```text
checkpoints/arabic_arabic_baseline_best.pt
checkpoints/arabic_arabic_block32_best.pt
```

Checkpoint files are stored locally and are ignored by Git under the project's current `.gitignore` configuration.

Temporary smoke-test reports were also created during development. They are not part of the main experimental comparison.

---

## 17. Testing and Verification

We verified the updated code using Python compilation and automated tests.

The full test suite was executed with:

```powershell
python -m pytest -v
```

Result:

```text
35 passed
```

We also verified the Arabic evaluation script:

```powershell
python -m py_compile experiments/evaluate_arabic_text_quality.py
python -m experiments.evaluate_arabic_text_quality
```

Both commands completed successfully.

The training script was also tested with command-line validation and a short smoke test.

---

## 18. Lesson Summary

In this lesson, we extended our GPT training pipeline to support Arabic text while preserving the existing English workflow.

We introduced language-dependent dataset loading and dynamically constructed a character-level tokenizer from the selected training data.

We also updated the training script to use the correct vocabulary size and save tokenizer information inside checkpoints.

We trained two Arabic models using different context window sizes and compared their validation results.

We then evaluated Arabic generation using Random, Temperature, Greedy, and Top-k Sampling.

Finally, we created a text quality evaluation tool that calculates Distinct-n, Repetition-n, Character Distribution, Character Entropy, and Normalized Entropy.

The most important lessons were:

- A tokenizer must match the vocabulary used during model training.
- A larger context window does not automatically produce better results.
- A lower validation loss does not guarantee coherent generated text.
- Sampling strategies change token selection but cannot replace knowledge that the model has not learned.
- Higher diversity does not necessarily mean higher linguistic quality.
- Entropy measures character distribution, not semantic meaning.
- Multiple evaluation methods are needed to understand model behavior.

**Lesson 13 Completed: Training GPT on Arabic Text.**