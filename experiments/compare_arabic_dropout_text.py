
# ==========================================
# Lesson 18: Comparing Arabic Dropout Experiments
# Dropout 0.0 vs 0.1 vs 0.2
# ==========================================

from pathlib import Path

from experiments import compare_generated_text as comparison


# ==========================================
# 1. Define Arabic Dropout Checkpoints
# ==========================================

comparison.CHECKPOINT_NAMES = {
    "AR-DROPOUT-0.0": "arabic_lesson18_arabic_dropout_00_best.pt",
    "AR-DROPOUT-0.1": "arabic_lesson18_arabic_dropout_01_best.pt",
    "AR-DROPOUT-0.2": "arabic_lesson18_arabic_dropout_02_best.pt",
}


# ==========================================
# 2. Configure Arabic Prompts
# ==========================================

comparison.PROMPTS = {
    "arabic": ["في"],
}


# ==========================================
# 3. Define a Separate Output Report
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

comparison.OUTPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "lesson18_arabic_dropout_text_comparison.json"
)


# ==========================================
# 4. Run Arabic Dropout Comparison
# ==========================================

if __name__ == "__main__":

    comparison.compare_generated_text()