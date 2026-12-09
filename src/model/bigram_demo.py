import torch.nn.functional as F

# ==========================================
# 1. استيراد المكتبات
# ==========================================

import torch

from src.model.bigram import BigramLanguageModel

# ==========================================
# 2. تحديد حجم المفردات
# ==========================================

vocab_size = 100


# ==========================================
# 3. إنشاء النموذج
# ==========================================

model = BigramLanguageModel(vocab_size)

# ==========================================
# إنشاء Optimizer
# ==========================================

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# ==========================================
# 4. إنشاء بيانات Input وTarget
# ==========================================

tokens = torch.tensor([1, 2, 3, 4, 5])

# Input: الرموز الحالية
x = tokens[:-1]

# Target: الرمز التالي الصحيح
y = tokens[1:]

print("\nInput (x):")
print(x)

print("\nTarget (y):")
print(y)

# تمرير Input إلى النموذج

logits = model(x)

# ==========================================
# 5. حساب Loss
# ==========================================

loss = F.cross_entropy(logits, y)

print("\nLoss:")
print(loss.item())

# ==========================================
# 6. عرض النتائج
# ==========================================

print("Input:")
print(x)

print("\nLogits Shape:")
print(logits.shape)

print("\nLogits:")
print(logits)

# ==========================================
# 7. تدريب نموذج Bigram
# ==========================================

print("\nTraining Bigram Model:")

for step in range(101):

    # تصفير التدرجات السابقة
    optimizer.zero_grad()

    # تمرير البيانات إلى النموذج
    logits = model(x)

    # حساب الخطأ
    loss = F.cross_entropy(logits, y)

    # حساب التدرجات
    loss.backward()

    # تحديث أوزان النموذج
    optimizer.step()

    # طباعة النتائج كل 10 خطوات
    if step % 10 == 0:
        print(f"Step: {step}, Loss: {loss.item():.4f}")

# ==========================================
# 8. تقييم النموذج بعد التدريب
# ==========================================

with torch.no_grad():

    # حساب التوقعات باستخدام الأوزان الجديدة
    logits = model(x)

    # تحويل التوقعات إلى احتمالات
    probs = torch.softmax(logits, dim=-1)

    # حساب Loss النهائي
    final_loss = F.cross_entropy(logits, y)

print("\nFinal Loss:")
print(final_loss.item())

print("\nProbabilities After Training:")
print(probs)

print("\nSum of Probabilities:")
print(probs.sum(dim=-1))

# ==========================================
# 9. توليد رموز جديدة
# ==========================================

context = torch.zeros((1, 1), dtype=torch.long)

generated_tokens = model.generate(
    context,
    max_new_tokens=20
)

print("\nGenerated Tokens:")
print(generated_tokens)

print("\nGenerated Shape:")
print(generated_tokens.shape)