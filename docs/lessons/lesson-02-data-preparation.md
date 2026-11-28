
# Lesson 02: Data Preparation

## 1. Lesson Objective

The objective of this lesson is to understand how to:
- Download a text dataset.
- Inspect and analyze text data.
- Analyze character frequency.
- Visualize character frequency.
- Inspect and clean text data.
- Split the dataset into training and validation sets.

## 2. Dataset

Dataset: Tiny Shakespeare

Source:
https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare

Original file:
data/raw/tiny_shakespeare.txt

Encoding: UTF-8

## 3. Dataset Inspection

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

## 4. Text Cleaning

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

## 5. Train / Validation Split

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

## 6. Project Structure

```text
data/
├── raw/
│   └── tiny_shakespeare.txt
└── processed/
    ├── tiny_shakespeare_clean.txt
    ├── train.txt
    └── validation.txt

docs/
├── lessons/
│   └── lesson-02-data-preparation.md
└── reports/
    └── lesson-02/
        └── top-20-characters.png

src/
└── data/
    ├── download_data.py
    ├── inspect_data.py
    ├── clean_data.py
    └── split2_data.py
```

## 7. Conclusion

The English Tiny Shakespeare dataset has been downloaded,
inspected, cleaned, and split into training and validation sets.

The dataset is now ready for the next stages of the language
model project.
