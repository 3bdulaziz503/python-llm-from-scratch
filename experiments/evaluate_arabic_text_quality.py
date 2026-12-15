
# ==========================================
# Lesson 13: Training GPT on Arabic Text
# Step 6: Evaluating Arabic Text Quality
# ==========================================


# 1. Import Libraries

import csv
import math
import unicodedata

from collections import Counter
from pathlib import Path


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GENERATION_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "arabic_sampling_comparison.txt"
)

VALIDATION_DATA = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "arabic_validation.txt"
)

OUTPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "arabic_text_quality.csv"
)


# ==========================================
# 3. Define Evaluation Settings
# ==========================================

STRATEGY_NAMES = [
    "Random Sampling",
    "Temperature Sampling (0.8)",
    "Greedy Sampling",
    "Top-k Sampling (40)"
]


# ==========================================
# 4. Load Generated Texts
# ==========================================

def load_generated_texts(report_path):

    if not report_path.exists():
        raise FileNotFoundError(
            f"Generation report not found: {report_path}"
        )

    lines = report_path.read_text(
        encoding="utf-8"
    ).splitlines()

    results = {}

    current_model = None
    pending_strategy = None
    waiting_for_text = False

    for line in lines:

        # Identify the current model

        if line.startswith("MODEL: "):

            current_model = line.replace(
                "MODEL: ",
                "",
                1
            )

            results[current_model] = {}

            continue

        # Identify the sampling strategy

        if line in STRATEGY_NAMES:

            pending_strategy = line

            continue

        # Skip the separator after the strategy name

        if (
            pending_strategy is not None
            and line.strip()
            and set(line.strip()) == {"-"}
        ):

            waiting_for_text = True

            continue

        # Read the generated text

        if waiting_for_text:

            results[current_model][pending_strategy] = line

            pending_strategy = None
            waiting_for_text = False

    if not results:
        raise ValueError(
            "No generated texts were found in the report."
        )

    for model_name, model_results in results.items():

        if len(model_results) != len(STRATEGY_NAMES):
            raise ValueError(
                f"Incomplete results for {model_name}. "
                f"Expected {len(STRATEGY_NAMES)} strategies, "
                f"found {len(model_results)}."
            )

    return results


# ==========================================
# 5. Calculate Distinct-n
# ==========================================

def calculate_distinct_n(text, n):

    # Create all character n-grams

    ngrams = [
        text[index:index + n]
        for index in range(len(text) - n + 1)
    ]

    # Avoid division by zero

    if not ngrams:
        return 0.0

    # Count unique n-grams

    unique_ngrams = set(ngrams)

    # Calculate the ratio

    return len(unique_ngrams) / len(ngrams)


# ==========================================
# 6. Calculate Character Distribution
# ==========================================

def classify_character(character):

    # Get Unicode information

    category = unicodedata.category(character)

    character_name = unicodedata.name(
        character,
        ""
    )

    # Classify whitespace

    if character.isspace():
        return "whitespace"

    # Classify numbers

    if category.startswith("N"):
        return "numbers"

    # Classify punctuation

    if category.startswith("P"):
        return "punctuation"

    # Classify Arabic characters

    if "ARABIC" in character_name:
        return "arabic"

    # Classify Latin characters

    if "LATIN" in character_name:
        return "latin"

    # Classify everything else

    return "other"


def calculate_character_distribution(text):

    categories = [
        "arabic",
        "latin",
        "numbers",
        "punctuation",
        "whitespace",
        "other"
    ]

    total_chars = len(text)

    # Initialize category counts

    counts = {
        category: 0
        for category in categories
    }

    # Count every character

    for character in text:

        category = classify_character(character)

        counts[category] += 1

    # Calculate category ratios

    distribution = {}

    for category in categories:

        count = counts[category]

        ratio = (
            count / total_chars
            if total_chars > 0
            else 0.0
        )

        distribution[f"{category}_count"] = count

        distribution[f"{category}_ratio"] = ratio

    return distribution


# ==========================================
# 7. Calculate Character Entropy
# ==========================================

def calculate_character_entropy(text):

    # Count the frequency of every character

    character_counts = Counter(text)

    total_chars = len(text)

    unique_chars = len(character_counts)

    # Handle empty text

    if total_chars == 0:
        return {
            "character_entropy": 0.0,
            "normalized_entropy": 0.0
        }

    # Calculate Shannon Entropy

    entropy = 0.0

    for count in character_counts.values():

        # Calculate the probability of this character

        probability = count / total_chars

        # Add its contribution to entropy

        entropy -= probability * math.log2(probability)

    # Normalize entropy to a range between 0 and 1

    if unique_chars > 1:

        max_entropy = math.log2(unique_chars)

        normalized_entropy = entropy / max_entropy

    else:

        normalized_entropy = 0.0

    return {
        "character_entropy": entropy,
        "normalized_entropy": normalized_entropy
    }


# ==========================================
# 8. Calculate Text Quality Metrics
# ==========================================

def evaluate_text(text):

    # Normalize Unicode representation

    text = unicodedata.normalize("NFC", text)

    total_chars = len(text)

    unique_chars = len(set(text))

    # Calculate Distinct-1, Distinct-2 and Distinct-3

    distinct_1 = calculate_distinct_n(text, 1)

    distinct_2 = calculate_distinct_n(text, 2)

    distinct_3 = calculate_distinct_n(text, 3)

    # Calculate repetition rates

    repetition_2 = 1 - distinct_2

    repetition_3 = 1 - distinct_3

    # Calculate character distribution

    character_distribution = calculate_character_distribution(
        text
    )

    # Calculate character entropy

    entropy_metrics = calculate_character_entropy(
        text
    )

    return {
        "total_chars": total_chars,
        "unique_chars": unique_chars,
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "repetition_2": repetition_2,
        "repetition_3": repetition_3,
        **character_distribution,
        **entropy_metrics
    }


# ==========================================
# 9. Load Reference Arabic Text
# ==========================================

def load_reference_text(validation_path, sample_length):

    if not validation_path.exists():
        raise FileNotFoundError(
            f"Validation data not found: {validation_path}"
        )

    validation_text = validation_path.read_text(
        encoding="utf-8"
    )

    validation_text = unicodedata.normalize(
        "NFC",
        validation_text
    )

    if len(validation_text) < sample_length:
        raise ValueError(
            "Validation text is shorter than the generated sample."
        )

    return validation_text[:sample_length]


# ==========================================
# 10. Run Evaluation
# ==========================================

generated_results = load_generated_texts(
    GENERATION_REPORT
)

# Find the longest generated sample

all_generated_texts = [
    text
    for model_results in generated_results.values()
    for text in model_results.values()
]

sample_length = max(
    len(text)
    for text in all_generated_texts
)

# Load a reference sample with the same length

reference_text = load_reference_text(
    VALIDATION_DATA,
    sample_length
)

results = []

# Evaluate the real Arabic reference text

reference_metrics = evaluate_text(
    reference_text
)

results.append({
    "model": "Reference",
    "strategy": "Validation Text",
    **reference_metrics
})


# Evaluate all generated texts

for model_name, model_results in generated_results.items():

    for strategy_name, generated_text in model_results.items():

        metrics = evaluate_text(
            generated_text
        )

        results.append({
            "model": model_name,
            "strategy": strategy_name,
            **metrics
        })


# ==========================================
# 11. Save Results to CSV
# ==========================================

OUTPUT_REPORT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fieldnames = [
    "model",
    "strategy",
    "total_chars",
    "unique_chars",
    "distinct_1",
    "distinct_2",
    "distinct_3",
    "repetition_2",
    "repetition_3",
    "character_entropy",
    "normalized_entropy",
    "arabic_count",
    "arabic_ratio",
    "latin_count",
    "latin_ratio",
    "numbers_count",
    "numbers_ratio",
    "punctuation_count",
    "punctuation_ratio",
    "whitespace_count",
    "whitespace_ratio",
    "other_count",
    "other_ratio"
]

with open(
    OUTPUT_REPORT,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(results)


# ==========================================
# 12. Display Evaluation Results
# ==========================================

print("\n" + "=" * 90)

print("ARABIC TEXT QUALITY EVALUATION")

print("=" * 90)

print(f"Reference Sample Length: {sample_length} characters")

print(f"Number of Generated Samples: {len(all_generated_texts)}")

print("\n" + "-" * 90)

for result in results:

    print(f"\nModel: {result['model']}")

    print(f"Strategy: {result['strategy']}")

    print(f"Total Characters: {result['total_chars']}")

    print(f"Unique Characters: {result['unique_chars']}")

    print(f"Distinct-1: {result['distinct_1']:.4f}")

    print(f"Distinct-2: {result['distinct_2']:.4f}")

    print(f"Distinct-3: {result['distinct_3']:.4f}")

    print(f"Repetition-2: {result['repetition_2']:.4f}")

    print(f"Repetition-3: {result['repetition_3']:.4f}")

    print(f"Character Entropy: {result['character_entropy']:.4f} bits")

    print(f"Normalized Entropy: {result['normalized_entropy']:.4f}")

    print("\nCharacter Distribution:")

    for category in [
        "arabic",
        "latin",
        "numbers",
        "punctuation",
        "whitespace",
        "other"
    ]:

        print(
            f"{category.capitalize():15}: "
            f"{result[f'{category}_count']:4} "
            f"({result[f'{category}_ratio']:.2%})"
        )

    print("-" * 90)


# ==========================================
# 13. Finish
# ==========================================

print("\nEvaluation Completed Successfully!")

print(f"Results Saved To: {OUTPUT_REPORT}")