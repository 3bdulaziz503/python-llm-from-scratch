
# ==========================================
# Lesson 10: Plot Training History
# ==========================================

import csv
from pathlib import Path

import matplotlib.pyplot as plt


# ------------------------------------------
# 1. تحديد مسارات المشروع والملفات
# ------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

csv_path = PROJECT_ROOT / "reports" / "training_history.csv"
plot_path = PROJECT_ROOT / "reports" / "training_history.png"


# ------------------------------------------
# 2. التأكد من وجود ملف CSV
# ------------------------------------------

if not csv_path.exists():
    raise FileNotFoundError(
        f"Training history file not found: {csv_path}"
    )


# ------------------------------------------
# 3. قراءة بيانات التدريب من CSV
# ------------------------------------------

iterations = []
train_losses = []
validation_losses = []

with open(csv_path, "r", newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)

    for row in reader:
        iterations.append(int(row["iteration"]))
        train_losses.append(float(row["train_loss"]))
        validation_losses.append(float(row["validation_loss"]))


# ------------------------------------------
# 4. رسم منحنيات الخسارة
# ------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    iterations,
    train_losses,
    label="Training Loss",
    marker="o"
)

plt.plot(
    iterations,
    validation_losses,
    label="Validation Loss",
    marker="o"
)

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()


# ------------------------------------------
# 5. حفظ الرسم وعرضه
# ------------------------------------------

plt.savefig(plot_path, dpi=300)

print(f"Training history plot saved to: {plot_path}")

plt.show()

