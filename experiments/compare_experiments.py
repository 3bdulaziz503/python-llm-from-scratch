
# ==========================================
# Lesson 10: Comparing Training Experiments
# ==========================================

# 1. Import Required Libraries

import csv
from pathlib import Path

import matplotlib.pyplot as plt


# 2. Define Project Paths

project_dir = Path(__file__).resolve().parents[1]

reports_dir = project_dir / "reports"

experiment_01_path = (
    reports_dir / "experiment_01_lr_001.csv"
)

experiment_02_path = (
    reports_dir / "experiment_02_lr_01.csv"
)

output_path = reports_dir / "experiment_comparison.png"


# 3. Function to Read Training History

def load_training_history(csv_path):

    iterations = []
    train_losses = []
    validation_losses = []

    with open(csv_path, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            iterations.append(int(row["iteration"]))

            train_losses.append(
                float(row["train_loss"])
            )

            validation_losses.append(
                float(row["validation_loss"])
            )

    return iterations, train_losses, validation_losses


# 4. Load Experiment 01

(
    iterations_01,
    train_losses_01,
    validation_losses_01
) = load_training_history(experiment_01_path)


# 5. Load Experiment 02

(
    iterations_02,
    train_losses_02,
    validation_losses_02
) = load_training_history(experiment_02_path)


# 6. Create the Comparison Figure

plt.figure(figsize=(12, 7))


# 7. Plot Experiment 01

plt.plot(
    iterations_01,
    train_losses_01,
    label="Experiment 01 - Train (LR=0.001)",
    linestyle="-",
    marker="o"
)

plt.plot(
    iterations_01,
    validation_losses_01,
    label="Experiment 01 - Validation (LR=0.001)",
    linestyle="--",
    marker="o"
)


# 8. Plot Experiment 02

plt.plot(
    iterations_02,
    train_losses_02,
    label="Experiment 02 - Train (LR=0.01)",
    linestyle="-",
    marker="s"
)

plt.plot(
    iterations_02,
    validation_losses_02,
    label="Experiment 02 - Validation (LR=0.01)",
    linestyle="--",
    marker="s"
)


# 9. Add Chart Information

plt.title("GPT Training Experiments Comparison")

plt.xlabel("Training Iterations")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()


# 10. Save the Comparison Chart

plt.savefig(output_path, dpi=300)

print("Experiment comparison chart saved to:")
print(output_path)


# 11. Display the Chart

plt.show()

