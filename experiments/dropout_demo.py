
import torch
import torch.nn as nn

# تثبيت العشوائية لتسهيل إعادة التجربة
torch.manual_seed(42)

# إنشاء بيانات تجريبية
x = torch.ones(6)

# إنشاء Dropout بنسبة 50%
dropout = nn.Dropout(p=0.5)

print("Original Input:")
print(x)

# ==========================================
# Training Mode
# ==========================================

dropout.train()

output_train_1 = dropout(x)
output_train_2 = dropout(x)

print("\n========== TRAINING MODE ==========")
print("First Output:")
print(output_train_1)

print("Second Output:")
print(output_train_2)

# ==========================================
# Evaluation Mode
# ==========================================

dropout.eval()

output_eval = dropout(x)

print("\n========== EVALUATION MODE ==========")
print("Evaluation Output:")
print(output_eval)