
# ==========================================
# Lesson 12: Model Evaluation
# Step 1: Perplexity Evaluation
# ==========================================

# 1. Import libraries

import csv
import math

from pathlib import Path


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# 3. Define Experiment Results File
# ==========================================

CSV_PATH = (
    PROJECT_ROOT
    / "reports"
    / "experiment_01_lr_001.csv"
)


# ==========================================
# 4. Calculate Perplexity
# ==========================================

def calculate_perplexity(loss):

    return math.exp(loss)


# ==========================================
# 5. Evaluate Experiment History
# ==========================================

def evaluate_experiment():

    # Check whether the CSV file exists
    if not CSV_PATH.exists():

        raise FileNotFoundError(
            f"Experiment file not found: {CSV_PATH}"
        )

    # Read experiment history
    with open(
        CSV_PATH,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        results = []

        for row in reader:

            iteration = int(row["iteration"])

            validation_loss = float(
                row["validation_loss"]
            )

            perplexity = calculate_perplexity(
                validation_loss
            )

            results.append({
                "iteration": iteration,
                "validation_loss": validation_loss,
                "perplexity": perplexity
            })

    # Check whether results were found
    if not results:

        raise ValueError(
            "No experiment results were found."
        )

    # Find the best evaluation result
    best_result = min(
        results,
        key=lambda result: result["validation_loss"]
    )

    # Display results
    print("=" * 65)
    print("PERPLEXITY EVALUATION")
    print("=" * 65)

    print(
        f"{'Iteration':<15}"
        f"{'Validation Loss':<20}"
        f"{'Perplexity':<15}"
    )

    print("-" * 65)

    for result in results:

        print(
            f"{result['iteration']:<15}"
            f"{result['validation_loss']:<20.4f}"
            f"{result['perplexity']:<15.4f}"
        )

    # Display best result
    print("\n" + "=" * 65)
    print("BEST EVALUATION RESULT")
    print("=" * 65)

    print(f"Best Iteration: {best_result['iteration']}")

    print(
        f"Best Validation Loss: "
        f"{best_result['validation_loss']:.4f}"
    )

    print(
        f"Best Perplexity: "
        f"{best_result['perplexity']:.4f}"
    )


# ==========================================
# 6. Run Evaluation
# ==========================================

if __name__ == "__main__":

    evaluate_experiment()