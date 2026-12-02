# ==========================================
# 1. استيراد المكتبات
# ==========================================

import torch
import torch.nn as nn

# ==========================================
# 2. بناء نموذج Bigram Language Model
# ==========================================

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    # ==========================================
    # 3. تنفيذ عملية التنبؤ
    # ==========================================

    def forward(self, idx):

        # استخراج درجات الرموز التالية
        logits = self.token_embedding_table(idx)

        return logits


    # ==========================================
    # 4. توليد الرموز الجديدة
    # ==========================================

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # الحصول على توقعات النموذج
            logits = self(idx)

            # اختيار توقعات آخر رمز
            logits = logits[:, -1, :]

            # تحويل التوقعات إلى احتمالات
            probs = torch.softmax(logits, dim=-1)

            # اختيار الرمز التالي عشوائياً حسب الاحتمالات
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # إضافة الرمز الجديد إلى التسلسل
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
