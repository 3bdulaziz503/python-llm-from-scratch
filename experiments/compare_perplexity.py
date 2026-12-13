
# ==========================================
# Lesson 12: Model Evaluation
# Step 2: Comparing Perplexity Across Experiments
# ==========================================

# 1. Import libraries

import csv
import math

from pathlib import Path


# ==========================================
# 2. Locate Project Directory
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"


# ==========================================
# 3. Calculate Perplexity
# ==========================================

def calculate_perplexity(loss):

    return math.exp(loss)


# ==========================================
# 4. Evaluate One Experiment
# ==========================================

def evaluate_experiment(csv_path):

    with open(
        csv_path,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        # Check required columns
        required_columns = {
            "iteration",
            "validation_loss"
        }

        if not required_columns.issubset(
            reader.fieldnames or []
        ):

            return None

        results = []

        for row in reader:

            validation_loss = float(
                row["validation_loss"]
            )

            iteration = int(
                row["iteration"]
            )

            results.append({
                "iteration": iteration,
                "validation_loss": validation_loss,
                "perplexity": calculate_perplexity(
                    validation_loss
                )
            })

    # Ignore empty experiment files
    if not results:

        return None

    # Find the best validation result
    best_result = min(
        results,
        key=lambda result: result["validation_loss"]
    )

    return {
        "experiment": csv_path.stem,
        "iteration": best_result["iteration"],
        "validation_loss": best_result["validation_loss"],
        "perplexity": best_result["perplexity"]
    }


# ==========================================
# 5. Compare All Experiments
# ==========================================

def compare_experiments():

    if not REPORTS_DIR.exists():

        raise FileNotFoundError(
            f"Reports directory not found: {REPORTS_DIR}"
        )

    # Collect experiment CSV files
    csv_files = sorted(
        list(REPORTS_DIR.glob("experiment_*.csv"))
        +
        list(REPORTS_DIR.glob("lesson11_*.csv"))
    )

    if not csv_files:

        raise FileNotFoundError(
            "No experiment CSV files were found."
        )

    comparison_results = []

    skipped_files = []

    for csv_path in csv_files:

        result = evaluate_experiment(csv_path)

        if result is None:

            skipped_files.append(csv_path.name)

        else:

            comparison_results.append(result)

    if not comparison_results:

        raise ValueError(
            "No valid experiment results were found."
        )

    # Sort experiments by lowest validation loss
    comparison_results.sort(
        key=lambda result: result["validation_loss"]
    )

    # ==========================================
    # 6. Display Comparison Results
    # ==========================================

    print("=" * 100)
    print("EXPERIMENT PERPLEXITY COMPARISON")
    print("=" * 100)

    print(
        f"{'Rank':<8}"
        f"{'Experiment':<38}"
        f"{'Best Iteration':<18}"
        f"{'Validation Loss':<20}"
        f"{'Perplexity':<15}"
    )

    print("-" * 100)

    for rank, result in enumerate(
        comparison_results,
        start=1
    ):

        print(
            f"{rank:<8}"
            f"{result['experiment']:<38}"
            f"{result['iteration']:<18}"
            f"{result['validation_loss']:<20.4f}"
            f"{result['perplexity']:<15.4f}"
        )

    # ==========================================
    # 7. Display Best Experiment
    # ==========================================

    best_experiment = comparison_results[0]

    print("\n" + "=" * 100)
    print("BEST EXPERIMENT")
    print("=" * 100)

    print(
        f"Experiment: {best_experiment['experiment']}"
    )

    print(
        f"Best Iteration: {best_experiment['iteration']}"
    )

    print(
        f"Validation Loss: "
        f"{best_experiment['validation_loss']:.4f}"
    )

    print(
        f"Perplexity: "
        f"{best_experiment['perplexity']:.4f}"
    )

    print(
        f"\nTotal Experiments Compared: "
        f"{len(comparison_results)}"
    )

    if skipped_files:

        print("\nSkipped Files:")

        for filename in skipped_files:

            print(f"- {filename}")


# ==========================================
# 8. Run Comparison
# ==========================================

if __name__ == "__main__":

    compare_experiments()