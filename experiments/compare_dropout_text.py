
# ==========================================
# Lesson 18: Comparing Dropout Experiments
# Dropout 0.0 vs 0.1 vs 0.2
# ==========================================

from pathlib import Path

from experiments import compare_generated_text as comparison


# ==========================================
# 1. Define Dropout Experiment Checkpoints
# ==========================================

comparison.CHECKPOINT_NAMES = {
    "DROPOUT-0.0": "lesson18_dropout_00_best.pt",
    "DROPOUT-0.1": "lesson18_dropout_01_best.pt",
    "DROPOUT-0.2": "lesson18_dropout_02_best.pt",
}


# ==========================================
# 2. Define a Separate Output Report
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

comparison.OUTPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "lesson18_dropout_text_comparison.json"
)


# ==========================================
# 3. Run Dropout Comparison
# ==========================================

if __name__ == "__main__":

    comparison.compare_generated_text()