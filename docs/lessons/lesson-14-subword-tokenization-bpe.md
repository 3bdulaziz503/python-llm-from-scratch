
# Lesson 14 — Subword Tokenization with Byte Pair Encoding (BPE)

## 1. Learning Objectives

In this lesson, we move beyond character-level tokenization and implement a basic Subword Tokenizer using Byte Pair Encoding (BPE).

By the end of this lesson, we should understand:

- Why character-level tokenization can be inefficient.
- What subword tokenization is and why modern language models use it.
- How Byte Pair Encoding learns frequent token combinations.
- How to implement BPE from scratch using Python.
- How to encode and decode English and Arabic text.
- How to compare character-level and subword tokenization.
- How to optimize BPE training using pair indexes.
- Why deterministic tie-breaking is important for correctness.
- How to validate optimization without changing the reference algorithm's output.

This implementation uses Python's standard library without relying on external tokenization packages such as `tiktoken` or `tokenizers`.

---

## 2. Why Do We Need Subword Tokenization?

In previous lessons, we used Character-Level Tokenization.

Each individual character was treated as a separate token.

For example:

```text
Text: hello

Tokens:
h | e | l | l | o
```

This approach has some advantages:

- It is simple to implement.
- It supports any character observed during training.
- It avoids the need for a predefined word vocabulary.

However, it also has limitations.

### 2.1 Large Sequence Lengths

A complete word may require several tokens.

For example:

```text
internationalization
```

A character tokenizer represents this word as 20 individual tokens.

Longer sequences require more positions in the model's context window.

### 2.2 Character-Level Vocabulary

Character-level vocabularies are relatively small, but they do not capture frequently occurring character combinations as individual tokens.

### 2.3 The Subword Solution

Subword tokenization attempts to find a balance between character-level and word-level tokenization.

Frequently occurring character combinations can become individual tokens, while less common combinations remain represented by smaller units.

For example:

```text
low
```

Initially:

```text
l | o | w
```

After learning merges:

```text
lo | w
```

The tokenizer learns which combinations are useful from the training data.

---

## 3. What Is Byte Pair Encoding (BPE)?

Byte Pair Encoding is a data compression algorithm adapted for tokenization.

The central idea is simple:

1. Start with small units.
2. Count adjacent pairs.
3. Find the most frequent pair.
4. Merge that pair into a new token.
5. Repeat the process.

Each merge creates a larger token.

### 3.1 Initial Representation

Consider:

```text
low lower low
```

Ignoring whitespace for the purpose of pair counting:

```text
l o w
l o w e r
l o w
```

The tokenizer begins with individual characters.

### 3.2 Counting Adjacent Pairs

The algorithm examines adjacent token pairs.

For example:

```text
l o w
```

Produces:

```text
(l, o)
(o, w)
```

The same process is applied to every word.

Pair frequencies must account for how often each word occurs in the training text.

### 3.3 Selecting the Most Frequent Pair

Suppose the pair frequencies are:

```text
(l, o): 3
(o, w): 3
(w, e): 1
(e, r): 1
```

The algorithm selects the most frequent pair.

If multiple pairs have the same frequency, the reference implementation preserves the first pair encountered in the original insertion order.

This tie-breaking behavior is important because it determines the sequence of future merges.

### 3.4 Merging the Selected Pair

If the selected pair is:

```text
(l, o)
```

It becomes:

```text
lo
```

The word changes from:

```text
l | o | w
```

to:

```text
lo | w
```

The algorithm then recalculates the affected pair frequencies.

### 3.5 Repeating the Process

The process continues until:

- The requested number of merges is reached.
- No adjacent pairs remain.

The number of merges controls how many additional subword tokens can be learned.

---

## 4. BPE Algorithm

The training algorithm can be represented as:

```text
Input: Training text and number of merges

1. Split text into words and whitespace segments.
2. Count word frequencies.
3. Represent each word as individual characters.
4. Build adjacent-pair frequencies.

5. Repeat:

   a. Find the most frequent pair.
   b. Select the first occurrence when frequencies are tied.
   c. Merge the selected pair.
   d. Update affected word representations.
   e. Update pair frequencies.

6. Build the final vocabulary.

Output: Vocabulary and ordered merge operations.
```

The learned merge sequence is essential.

The tokenizer must apply merges in exactly the same order during encoding.

---

## 5. Implementing BPETokenizer

The implementation is located at:

```text
src/tokenizer/bpe_tokenizer.py
```

The tokenizer uses Python's standard library:

```python
import re
from collections import Counter, defaultdict
```

### 5.1 Input Validation

The constructor validates:

- Training text must be a string.
- Training text cannot be empty.
- The number of merges must be an integer.
- The number of merges cannot be negative.

This prevents invalid inputs from silently producing incorrect results.

### 5.2 Splitting Text

The implementation uses:

```python
segments = re.findall(r"\s+|\S+", training_text)
```

This separates whitespace segments from non-whitespace segments.

Whitespace is preserved during encoding and decoding.

The implementation learns merges within non-whitespace segments and does not merge across whitespace boundaries.

### 5.3 Word Frequencies

Repeated words are counted using:

```python
word_frequencies = Counter(
    segment
    for segment in segments
    if not segment.isspace()
)
```

This avoids processing identical words independently during training.

For example:

```text
low lower low
```

The word `low` appears twice, so its pair contributions are multiplied by two.

### 5.4 Initial Tokens

Each word is initially represented as a list of characters:

```python
word_tokens = {
    word: list(word)
    for word in word_frequencies
}
```

### 5.5 Pair Frequency Calculation

Adjacent pairs are counted using:

```python
pair = (tokens[index], tokens[index + 1])
```

Their contribution is multiplied by the corresponding word frequency.

Mathematically:

\[
F(a,b)=\sum_w C(w)\cdot N((a,b),w)
\]

Where:

- \(F(a,b)\) is the frequency of pair \((a,b)\).
- \(C(w)\) is the frequency of word \(w\).
- \(N((a,b),w)\) is the number of occurrences of that pair in word \(w\).

### 5.6 Merging Pairs

The `_merge_pair()` method replaces adjacent occurrences of the selected pair.

For example:

```python
tokens = ["a", "a", "a"]

merged = BPETokenizer._merge_pair(
    tokens,
    ("a", "a")
)
```

Result:

```python
["aa", "a"]
```

The method processes tokens from left to right and merges non-overlapping occurrences.

---

## 6. Encoding and Decoding

The tokenizer provides two main operations.

### 6.1 Encoding

```python
encoded = tokenizer.encode("hello")
```

Encoding:

1. Splits the input into whitespace and non-whitespace segments.
2. Starts each non-whitespace segment as characters.
3. Applies learned merges in their original order.
4. Converts the resulting tokens into integer IDs.

Whitespace characters remain separate tokens.

### 6.2 Decoding

```python
decoded = tokenizer.decode(encoded)
```

Decoding maps token IDs back to their token strings and joins them.

For known vocabulary tokens, the original text can be reconstructed exactly.

### 6.3 Unknown Tokens

The implementation includes:

```text
<UNK>
```

If an unseen character appears during encoding, it is replaced by the unknown-token ID.

For example:

```python
tokenizer = BPETokenizer(
    training_text="hello",
    num_merges=10
)

encoded = tokenizer.encode("hello🙂")
```

The final token is `<UNK>`.

Decoding produces:

```text
hello<UNK>
```

This is a lossy fallback: the original unknown character cannot be recovered.

---

## 7. Comparing Character and BPE Tokenization

We created:

```text
experiments/compare_tokenizers.py
```

The experiment compares the existing Character Tokenizer with the new BPE implementation.

The comparison uses a sample of 50,000 characters from the Arabic training dataset.

### 7.1 Results

The experiment produced:

| Metric | Character Tokenizer | BPE |
|---|---:|---:|
| Sample size | 50,000 | 50,000 |
| Vocabulary size | 102 | 202 |
| Token count | 50,000 | 35,352 |
| Reconstruction | True | True |

Token reduction:

\[
\text{Reduction}=
\frac{50,000-35,352}{50,000}\times100
\]

\[
\text{Reduction}=29.30\%
\]

BPE represented the sample using approximately 29.30% fewer tokens.

### 7.2 Interpretation

The experiment demonstrates how learned subword units can reduce sequence length.

However, this is an educational comparison, not a perfectly controlled benchmark.

The token vocabularies have different sizes, and the tokenizer was trained on the same sample used for this initial comparison.

Therefore, we should not interpret this result as proof of generalization to unseen validation data.

---

## 8. BPE Training Performance

The initial implementation recalculated pair frequencies by scanning all words after every merge.

This approach becomes expensive as the training corpus grows.

We created:

```text
experiments/benchmark_bpe.py
```

The benchmark measures training time for three sample sizes:

```python
sample_sizes = [
    50_000,
    100_000,
    200_000
]
```

The benchmark excludes file-reading time and uses 100 merges.

### 8.1 Original Implementation

The original training measurements were:

| Sample Size | Training Time |
|---:|---:|
| 50,000 | 1.316 seconds |
| 100,000 | 2.590 seconds |
| 200,000 | 3.708 seconds |

These measurements were taken before the optimization.

### 8.2 The Performance Problem

After each merge, the original implementation recalculated pair frequencies across all words.

Most words were unaffected by a particular merge.

Reprocessing every word was therefore unnecessary.

### 8.3 Pair Index Optimization

We introduced three data structures:

```python
pair_frequencies
pair_to_words
pair_first_positions
```

Their purposes are:

| Structure | Purpose |
|---|---|
| `pair_frequencies` | Stores the frequency of each adjacent pair |
| `pair_to_words` | Identifies words containing each pair |
| `pair_first_positions` | Preserves the earliest occurrence of each pair |

Instead of rebuilding every pair frequency from scratch, the optimized algorithm updates only words containing the selected pair.

### 8.4 Why Is the First Position Important?

The original implementation used:

```python
pair_frequencies.most_common(1)[0][0]
```

Python's `Counter` preserves insertion order when frequencies are tied.

Our first optimization used sets to track affected words.

Sets do not preserve the original word insertion order.

Consequently, the optimized implementation could choose a different pair when two pairs had equal frequencies.

This caused subsequent merges to diverge from the reference implementation.

### 8.5 Correcting Tie-Breaking

We added:

```python
word_order
pair_first_positions
```

Each pair is associated with its earliest position:

```python
(word_index, token_index)
```

When frequencies are tied, the optimized implementation chooses the pair with the smallest first position.

Conceptually:

\[
P^*=
\underset{P:F(P)=F_{\max}}{\operatorname{argmin}}
\operatorname{FirstPosition}(P)
\]

This reproduces the reference implementation's selection rule.

The correction allowed us to retain the performance optimization without changing the merge sequence.

---

## 9. Validating Optimization Correctness

We created:

```text
experiments/validate_bpe_optimization.py
```

This script implements a reference BPE training algorithm and compares its merge sequence against the optimized implementation.

The validation uses:

- The first 50,000 characters of the Arabic training data.
- 100 merge operations.
- The original reference algorithm.
- The optimized implementation.

### 9.1 Validation Results

```text
BPE OPTIMIZATION CORRECTNESS VALIDATION

Reference merges: 100
Optimized merges: 100
Matching merge positions: 100
Merge sequences identical: True

All merge operations match perfectly.
```

This confirms that both implementations selected the same 100 merge operations in the same order on the validation sample.

### 9.2 Why Is This Important?

An optimization is not correct merely because it produces a faster result.

It must preserve the intended behavior.

Even one different merge can change later pair frequencies and cause the remaining merge sequence to diverge.

The validation script provides direct evidence that the optimized implementation preserves the reference behavior for the tested input.

---

## 10. Final Performance Measurements

After correcting tie-breaking, we ran the optimized benchmark three times.

The measurements were:

| Sample Size | Run 1 | Run 2 | Run 3 |
|---:|---:|---:|---:|
| 50,000 | 0.189 | 0.249 | 0.183 |
| 100,000 | 0.416 | 0.469 | 0.443 |
| 200,000 | 1.260 | 1.078 | 1.198 |

All times are in seconds.

We use the median of the three measurements:

| Sample Size | Original | Optimized Median |
|---:|---:|---:|
| 50,000 | 1.316 | 0.189 |
| 100,000 | 2.590 | 0.443 |
| 200,000 | 3.708 | 1.198 |

### 10.1 Performance Improvement

Speedup is calculated as:

\[
\text{Speedup}=
\frac{\text{Original Time}}
{\text{Optimized Time}}
\]

Time reduction is calculated as:

\[
\text{Reduction}=
\frac{\text{Original Time}-\text{Optimized Time}}
{\text{Original Time}}\times100
\]

Results:

| Sample Size | Speedup | Time Reduction |
|---:|---:|---:|
| 50,000 | 6.96x | 85.64% |
| 100,000 | 5.85x | 82.90% |
| 200,000 | 3.09x | 67.66% |

The optimization substantially reduced training time for all tested sample sizes.

### 10.2 Benchmark Limitations

The original implementation was measured once per sample size, while the optimized implementation was measured three times.

Therefore, this comparison is useful for demonstrating the improvement, but it is not a fully controlled statistical comparison.

For a more rigorous benchmark, both implementations should be measured repeatedly under the same conditions.

---

## 11. Automated Tests

We created:

```text
tests/test_bpe_tokenizer.py
```

The test suite covers:

1. Learning merges.
2. Deterministic tie-breaking.
3. Merging adjacent pairs.
4. English encode/decode round-trip.
5. Arabic encode/decode round-trip.
6. Vocabulary size.
7. Unknown-character handling.
8. Empty training text validation.
9. Negative merge-count validation.
10. Invalid training-text type.
11. Invalid merge-count type.
12. Invalid token-ID handling.

### 11.1 Final Test Results

BPE-specific tests:

```text
12 passed
```

Complete project test suite:

```text
47 passed
```

All tests passed successfully after the optimization and tie-breaking correction.

---

## 12. Implementation Limitations

This implementation is an educational BPE tokenizer, not a production-ready GPT tokenizer.

Important limitations include:

### 12.1 Unicode Character-Based BPE

The implementation starts with Unicode characters rather than UTF-8 bytes.

Modern GPT tokenization systems may use byte-level tokenization.

### 12.2 No Byte Fallback

Unknown characters are represented using `<UNK>`.

This means the original character cannot be reconstructed from the unknown token.

### 12.3 Simplified Pre-Tokenization

The implementation separates whitespace and non-whitespace segments.

It does not implement the more sophisticated pre-tokenization rules used by production tokenizers.

### 12.4 Basic Encoding Strategy

Encoding applies learned merges in sequence to each segment.

This is suitable for understanding BPE, but it is not intended to reproduce the performance or full behavior of production tokenizers.

---

## 13. Key Lessons Learned

In this lesson, we learned that:

- Character tokenization can create long sequences.
- Subword tokenization learns frequent combinations from data.
- BPE builds its vocabulary through iterative pair merging.
- Word frequencies must be considered when calculating pair frequencies.
- Encoding must apply merges in the same order in which they were learned.
- Tie-breaking is part of algorithm correctness.
- Incremental indexing can avoid unnecessary recomputation.
- Performance optimization must be validated against a reference implementation.
- Automated tests and benchmarks measure different aspects of software quality.

Most importantly, we learned that a faster algorithm is only a successful optimization when it preserves the expected behavior.

---

## 14. Files Created

| File | Purpose |
|---|---|
| `src/tokenizer/bpe_tokenizer.py` | BPE tokenizer implementation |
| `tests/test_bpe_tokenizer.py` | BPE unit tests |
| `experiments/compare_tokenizers.py` | Character vs BPE comparison |
| `experiments/benchmark_bpe.py` | Training performance benchmark |
| `experiments/validate_bpe_optimization.py` | Reference correctness validation |
| `docs/lessons/lesson-14-subword-tokenization-bpe.md` | Lesson documentation |

---

## 15. Lesson Summary

We implemented a basic BPE tokenizer from scratch and tested it on English and Arabic text.

We then identified a performance bottleneck, introduced pair indexes, discovered a tie-breaking issue, and corrected it.

The final optimized implementation:

- Learned 100 merges matching the reference implementation.
- Passed all 12 BPE-specific tests.
- Passed all 47 project tests.
- Reduced measured training time by approximately 67.66% to 85.64% across the tested sample sizes.

This completes Lesson 14 — Subword Tokenization with Byte Pair Encoding.

**Next lesson:** We will build on our understanding of tokenization and explore how subword tokenization can be integrated into the GPT training pipeline.