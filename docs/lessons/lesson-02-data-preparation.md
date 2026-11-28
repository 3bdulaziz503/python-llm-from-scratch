
# Lesson 02: Data Preparation

## 1. Lesson Objective

The objective of this lesson is to understand how to:

- Download text datasets.
- Inspect and analyze text data.
- Analyze character frequency.
- Visualize character frequency.
- Inspect and clean text data.
- Split datasets into training and validation sets.
- Prepare datasets in both English and Arabic.

## 2. English Dataset: Tiny Shakespeare

Dataset: Tiny Shakespeare

Source:
https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare

Original file:
data/raw/tiny_shakespeare.txt

Encoding: UTF-8

### 2.1 Dataset Inspection

Results:

- Characters: 1,115,394
- Words: 202,651
- Lines: 40,000
- Unique characters: 65
- Whitespace characters: 209,892
- Newline characters: 40,000

The 20 most frequent characters were analyzed using Python Counter.

Visualization:
docs/reports/lesson-02/top-20-characters.png

### 2.2 Text Cleaning

Script:
src/data/clean_data.py

Processing included:

- Normalizing line endings.
- Removing UTF-8 BOM if present.
- Removing null characters if present.
- Preserving punctuation and text structure.

Output:
data/processed/tiny_shakespeare_clean.txt

Results:

| Metric | Before | After |
|---|---:|---:|
| Characters | 1,115,394 | 1,115,394 |
| Lines | 40,000 | 40,000 |
| Empty lines | 7,223 | 7,223 |

The original dataset was preserved.

### 2.3 Train / Validation Split

Script:
src/data/split2_data.py

Split ratio:

- Training: 90%
- Validation: 10%

Results:

| Dataset | Characters | Percentage |
|---|---:|---:|
| Training | 1,003,854 | 90% |
| Validation | 111,540 | 10% |
| Total | 1,115,394 | 100% |

Verification:

- Training file exists: True
- Validation file exists: True
- Data preserved: True

Output files:

- data/processed/train.txt
- data/processed/validation.txt

## 3. Arabic Dataset: ArabicText-Large

Dataset: ArabicText-Large

Source:
https://huggingface.co/datasets/Jr23xd23/ArabicText-Large

Publisher: Jr23xd23

Sampling method: Hugging Face streaming

Sample size: 1,000 articles

Encoding: UTF-8

Original file:
data/raw/arabic_text.txt

### 3.1 Dataset Download

Script:
src/data/download_arabic_data.py

The dataset was accessed using the Hugging Face datasets library.

Streaming was used to retrieve the first 1,000 articles without downloading the complete dataset.

Results:

- Articles saved: 1,000
- Characters: 6,876,320
- File size: 12,404,440 bytes

### 3.2 Dataset Inspection

Script:
src/data/inspect_arabic_data.py

Results:

- Characters: 6,876,320
- Words: 1,150,725
- Lines: 2,999
- Unique characters: 667
- Newline characters: 2,998
- Null characters: 0
- Tab characters: 0

The 20 most frequent characters were analyzed using Python Counter.

The most frequent characters included:

| Character | Frequency |
|---|---:|
| Space | 1,148,725 |
| ا | 800,295 |
| ل | 633,275 |
| ي | 442,205 |
| م | 345,650 |
| و | 302,144 |
| ن | 291,557 |
| ر | 251,930 |
| ت | 231,795 |
| ب | 195,718 |

The Arabic dataset contains a larger character vocabulary than the English dataset.

### 3.3 Arabic Text Cleaning

Script:
src/data/clean_arabic_data.py

Processing included:

- Normalizing line endings.
- Removing UTF-8 BOM if present.
- Removing null characters if present.
- Preserving Arabic letters, diacritics, punctuation, and text structure.

Output:
data/processed/arabic_text_clean.txt

Results:

| Metric | Before | After |
|---|---:|---:|
| Characters | 6,876,320 | 6,876,320 |
| Lines | 2,999 | 2,999 |
| Null characters | 0 | 0 |

Data preserved: True

No changes were necessary because the original text passed the implemented cleaning checks.

### 3.4 Arabic Train / Validation Split

Script:
src/data/split_arabic_data.py

Split ratio:

- Training: 90%
- Validation: 10%

Results:

| Dataset | Characters | Percentage |
|---|---:|---:|
| Training | 6,188,688 | 90% |
| Validation | 687,632 | 10% |
| Total | 6,876,320 | 100% |

Verification:

- Training file exists: True
- Validation file exists: True
- Data preserved: True

Output files:

- data/processed/arabic_train.txt
- data/processed/arabic_validation.txt

## 4. Project Structure

```text
data/
├── raw/
│   ├── tiny_shakespeare.txt
│   └── arabic_text.txt
│
└── processed/
    ├── tiny_shakespeare_clean.txt
    ├── train.txt
    ├── validation.txt
    ├── arabic_text_clean.txt
    ├── arabic_train.txt
    └── arabic_validation.txt

docs/
├── lessons/
│   └── lesson-02-data-preparation.md
└── reports/
    └── lesson-02/
        └── top-20-characters.png

src/
├── data/
│   ├── download_data.py
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── split2_data.py
│   ├── download_arabic_data.py
│   ├── inspect_arabic_data.py
│   ├── clean_arabic_data.py
│   └── split_arabic_data.py
│
└── tokenizer/
```

## 5. Conclusion

In this lesson, two text datasets were successfully prepared:

1. Tiny Shakespeare (English).
2. ArabicText-Large (Arabic), using a sample of 1,000 articles.

Both datasets were downloaded, inspected, cleaned, and split into training and validation sets using a 90/10 ratio.

The original datasets were preserved, and the processed datasets are ready for the next stages of the language model project.

The next lesson will introduce character-level tokenization and the conversion of text into numerical representations that PyTorch models can process.
