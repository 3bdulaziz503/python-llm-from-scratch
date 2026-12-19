
# ==========================================
# Lesson 16: Training GPT with BPE
# Step 2: Evaluating Generated Text Quality
# English and Arabic
# Character Tokenizer vs BPE Tokenizer
# ==========================================


# 1. Import Libraries

import csv
import json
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
    / "generated_text_comparison.json"
)

VALIDATION_DATA = {
    "english": (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "validation.txt"
    ),
    "arabic": (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "arabic_validation.txt"
    )
}

OUTPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "text_quality_comparison.csv"
)


# ==========================================
# 3. Define Evaluation Settings
# ==========================================

EXPECTED_MODELS = [
    "ENG-CHAR",
    "ENG-BPE",
    "AR-CHAR",
    "AR-BPE"
]

EXPECTED_STRATEGIES = [
    "Random Sampling",
    "Greedy Sampling"
]

EXPECTED_SAMPLE_LENGTH = 300

LANGUAGE_NAMES = {
    "english": "English",
    "arabic": "Arabic"
}


# ==========================================
# 4. Load Generated Texts
# ==========================================

def load_generated_texts(report_path):

    if not report_path.exists():

        raise FileNotFoundError(
            f"Generation report not found: {report_path}"
        )

    with open(
        report_path,
        "r",
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    if not isinstance(results, dict):

        raise ValueError(
            "Generation report must contain a JSON object."
        )

    # Validate that all expected models exist

    for model_name in EXPECTED_MODELS:

        if model_name not in results:

            raise ValueError(
                f"Missing model in generation report: {model_name}"
            )

    # Validate every model's generated samples

    for model_name, model_results in results.items():

        if "language" not in model_results:

            raise ValueError(
                f"Missing language information for {model_name}."
            )

        if model_results["language"] not in VALIDATION_DATA:

            raise ValueError(
                f"Unsupported language for {model_name}: "
                f"{model_results['language']}"
            )

        if "samples" not in model_results:

            raise ValueError(
                f"Missing samples for {model_name}."
            )

        samples = model_results["samples"]

        if len(samples) != len(EXPECTED_STRATEGIES) * (
            3 if model_results["language"] == "english" else 1
        ):

            raise ValueError(
                f"Unexpected number of samples for {model_name}. "
                f"Found {len(samples)}."
            )

        for sample in samples:

            required_fields = [
                "prompt",
                "strategy",
                "generated_text",
                "generated_characters"
            ]

            for field in required_fields:

                if field not in sample:

                    raise ValueError(
                        f"Missing field '{field}' "
                        f"in a sample from {model_name}."
                    )

            if sample["strategy"] not in EXPECTED_STRATEGIES:

                raise ValueError(
                    f"Unexpected strategy in {model_name}: "
                    f"{sample['strategy']}"
                )

            if sample["generated_characters"] != len(
                sample["generated_text"]
            ):

                raise ValueError(
                    f"Character count mismatch in {model_name}."
                )

            if len(sample["generated_text"]) != EXPECTED_SAMPLE_LENGTH:

                raise ValueError(
                    f"Unexpected generated text length in {model_name}. "
                    f"Expected {EXPECTED_SAMPLE_LENGTH}, "
                    f"found {len(sample['generated_text'])}."
                )

    print("Generated text report loaded and validated successfully.")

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

def calculate_character_entropy(text, reference_alphabet):

    # Validate the reference alphabet

    if not isinstance(reference_alphabet, (set, frozenset)):

        raise TypeError(
            "reference_alphabet must be a set or frozenset."
        )

    if not reference_alphabet:

        raise ValueError(
            "reference_alphabet cannot be empty."
        )

    # Normalize the reference alphabet

    reference_alphabet = {
        unicodedata.normalize("NFC", character)
        for character in reference_alphabet
    }

    alphabet_size = len(reference_alphabet)

    # Count the frequency of every character

    character_counts = Counter(text)

    total_chars = len(text)

    unique_chars = set(character_counts)

    # Identify characters outside the reference alphabet

    out_of_alphabet_chars = (
        unique_chars - reference_alphabet
    )

    out_of_alphabet_count = sum(
        character_counts[character]
        for character in out_of_alphabet_chars
    )

    out_of_alphabet_unique_chars = len(
        out_of_alphabet_chars
    )

    # Handle empty text

    if total_chars == 0:

        return {
            "character_entropy": 0.0,
            "normalized_entropy": None,
            "alphabet_size": alphabet_size,
            "out_of_alphabet_count": 0,
            "out_of_alphabet_unique_chars": 0
        }

    # Calculate Shannon Entropy

    entropy = 0.0

    for count in character_counts.values():

        # Calculate the probability of this character

        probability = count / total_chars

        # Add its contribution to entropy

        entropy -= probability * math.log2(probability)

    # Normalize entropy using the reference alphabet

    if out_of_alphabet_unique_chars > 0:

        normalized_entropy = None

    elif alphabet_size > 1:

        max_entropy = math.log2(alphabet_size)

        normalized_entropy = entropy / max_entropy

    else:

        normalized_entropy = 0.0

    return {
        "character_entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "alphabet_size": alphabet_size,
        "out_of_alphabet_count": out_of_alphabet_count,
        "out_of_alphabet_unique_chars": out_of_alphabet_unique_chars
    }


# ==========================================
# 8. Calculate Text Quality Metrics
# ==========================================

def evaluate_text(text, reference_alphabet):

    # Normalize Unicode representation

    text = unicodedata.normalize("NFC", text)

    total_chars = len(text)

    unique_chars = len(set(text))

    # Calculate Character Distinct-1, Distinct-2 and Distinct-3

    distinct_1 = calculate_distinct_n(text, 1)

    distinct_2 = calculate_distinct_n(text, 2)

    distinct_3 = calculate_distinct_n(text, 3)

    # Calculate character n-gram repetition rates

    repetition_2 = 1 - distinct_2

    repetition_3 = 1 - distinct_3

    # Calculate character distribution

    character_distribution = calculate_character_distribution(
        text
    )

    # Calculate character entropy

    entropy_metrics = calculate_character_entropy(
        text,
        reference_alphabet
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
# 9. Load Reference Text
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
            f"Validation text is shorter than the requested "
            f"sample length: {validation_path}"
        )

    return validation_text[:sample_length]


def load_reference_alphabet(validation_path):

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

    reference_alphabet = frozenset(validation_text)

    if not reference_alphabet:

        raise ValueError(
            f"Validation data is empty: {validation_path}"
        )

    return reference_alphabet


# ==========================================
# 10. Run Evaluation
# ==========================================

def run_evaluation():

    # Load generated texts

    generated_results = load_generated_texts(
        GENERATION_REPORT
    )

    results = []

    # Load reference texts and full reference alphabets

    reference_texts = {}

    reference_alphabets = {}

    for language, validation_path in VALIDATION_DATA.items():

        reference_text = load_reference_text(
            validation_path,
            EXPECTED_SAMPLE_LENGTH
        )

        reference_alphabet = load_reference_alphabet(
            validation_path
        )

        reference_texts[language] = reference_text

        reference_alphabets[language] = reference_alphabet

    # Calculate the fixed alphabet size for each language

    language_alphabet_sizes = {
        language: len(alphabet)
        for language, alphabet in reference_alphabets.items()
    }

    print("\nReference Language Alphabet Sizes:")

    for language, alphabet_size in language_alphabet_sizes.items():

        print(
            f"{LANGUAGE_NAMES[language]}: {alphabet_size} characters"
        )

    # Evaluate reference texts

    for language, reference_text in reference_texts.items():

        reference_metrics = evaluate_text(
            reference_text,
            reference_alphabets[language]
        )

        results.append({
            "language": language,
            "model": "Reference",
            "tokenizer": "N/A",
            "strategy": "Validation Text",
            "prompt": "N/A",
            **reference_metrics
        })

    # Evaluate all generated texts

    for model_name, model_results in generated_results.items():

        language = model_results["language"]

        tokenizer_type = model_results["tokenizer"]

        for sample in model_results["samples"]:

            # Evaluate generated continuation only

            generated_text = sample["generated_text"]

            metrics = evaluate_text(
                generated_text,
                reference_alphabets[language]
            )

            results.append({
                "language": language,
                "model": model_name,
                "tokenizer": tokenizer_type,
                "strategy": sample["strategy"],
                "prompt": sample["prompt"],
                **metrics
            })

    return results


# ==========================================
# 11. Save Results to CSV
# ==========================================

def save_results(results):

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "language",
        "model",
        "tokenizer",
        "strategy",
        "prompt",
        "total_chars",
        "unique_chars",
        "alphabet_size",
        "out_of_alphabet_count",
        "out_of_alphabet_unique_chars",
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

    print("\nResults Saved Successfully!")
    print(f"Output Report: {OUTPUT_REPORT}")


# ==========================================
# 12. Display Evaluation Results
# ==========================================

def display_results(results):

    print("\n" + "=" * 100)

    print("ENGLISH AND ARABIC TEXT QUALITY EVALUATION")

    print("=" * 100)

    print(
        f"Generated Sample Length: "
        f"{EXPECTED_SAMPLE_LENGTH} characters"
    )

    generated_samples = [
        result
        for result in results
        if result["model"] != "Reference"
    ]

    print(
        f"Number of Generated Samples: "
        f"{len(generated_samples)}"
    )

    print(
        f"Number of Reference Samples: "
        f"{len(results) - len(generated_samples)}"
    )

    print("\n" + "-" * 100)

    for result in results:

        print(f"\nLanguage: {LANGUAGE_NAMES[result['language']]}")

        print(f"Model: {result['model']}")

        print(f"Tokenizer: {result['tokenizer']}")

        print(f"Strategy: {result['strategy']}")

        print(f"Prompt: {result['prompt']}")

        print(f"Total Characters: {result['total_chars']}")

        print(f"Unique Characters: {result['unique_chars']}")

        print(f"Alphabet Size: {result['alphabet_size']}")

        print(
            f"Out-of-Alphabet Characters: "
            f"{result['out_of_alphabet_count']}"
        )

        print(
            f"Unique Out-of-Alphabet Characters: "
            f"{result['out_of_alphabet_unique_chars']}"
        )

        print(f"Distinct-1: {result['distinct_1']:.4f}")

        print(f"Distinct-2: {result['distinct_2']:.4f}")

        print(f"Distinct-3: {result['distinct_3']:.4f}")

        print(f"Repetition-2: {result['repetition_2']:.4f}")

        print(f"Repetition-3: {result['repetition_3']:.4f}")

        print(
            f"Character Entropy: "
            f"{result['character_entropy']:.4f} bits"
        )

        normalized_entropy = result["normalized_entropy"]

        if normalized_entropy is None:

            print(
                "Normalized Entropy: N/A "
                "(out-of-alphabet characters detected)"
            )

        else:

            print(
                f"Normalized Entropy: "
                f"{normalized_entropy:.4f}"
            )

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

        print("-" * 100)


# ==========================================
# 13. Main
# ==========================================

def main():

    results = run_evaluation()

    save_results(results)

    display_results(results)

    print("\n" + "=" * 100)

    print("Evaluation Completed Successfully!")

    print(f"Results Saved To: {OUTPUT_REPORT}")

    print("=" * 100)


# ==========================================
# 14. Run Evaluation
# ==========================================

if __name__ == "__main__":

    main()