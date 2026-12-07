# Lesson 06: Multi-Head Attention

## 1. Lesson Objectives

في هذا الدرس انتقلنا من Single-Head Attention إلى Multi-Head Attention، وتعلمنا كيف يستطيع النموذج استخدام عدة رؤوس انتباه مستقلة لمعالجة المعلومات من زوايا مختلفة.

بنهاية الدرس أصبحنا قادرين على:

- فهم الفرق بين Single-Head وMulti-Head Attention.
- إنشاء عدة Attention Heads مستقلة.
- فهم استقلال أوزان Query وKey وValue.
- دمج مخرجات الرؤوس باستخدام Concatenation.
- استخدام Projection Layer.
- تطبيق Dropout في موضعين مختلفين.
- فهم انتقال Gradients أثناء Backpropagation.
- اختبار بنية Multi-Head Attention باستخدام Pytest.

---

## 2. From Single-Head to Multi-Head Attention

في الدرس السابق تعلمنا Single-Head Self-Attention.

يستخدم رأس انتباه واحد:

- Query
- Key
- Value
- Attention Scores
- Attention Weights
- Weighted Sum

لكن استخدام رأس واحد يعني أن النموذج يعتمد على عملية انتباه واحدة فقط في كل طبقة.

لحل ذلك نستخدم Multi-Head Attention.

الفكرة هي تشغيل عدة Attention Heads بالتوازي، بحيث يمتلك كل رأس أوزانه المستقلة ويتعلم أنماطًا مختلفة من العلاقات بين الرموز.

مثال:

لدينا:

- Number of Heads = 3
- Embedding Dimension = 12
- Head Size = 4

كل رأس يستقبل Embedding بحجم 12 ويُنتج تمثيلًا بحجم 4.

وبالتالي:

3 × 4 = 12

---

## 3. Architecture of Multi-Head Attention

تتكون البنية من المراحل التالية:

1. استقبال Input Tensor.
2. تمرير المدخلات إلى جميع Attention Heads.
3. تنفيذ Self-Attention داخل كل رأس بصورة مستقلة.
4. دمج مخرجات الرؤوس باستخدام Concatenation.
5. تمرير الناتج إلى Projection Layer.
6. تطبيق Projection Dropout.
7. إرجاع Output Tensor.

### Architecture Flow

Input

↓

Head 1 ─┐

Head 2 ─┼── Concatenation

Head 3 ─┘

↓

Projection Layer

↓

Projection Dropout

↓

Final Output

---

## 4. Understanding Tensor Shapes

استخدمنا الإعداد التالي في التجارب:

| Parameter | Value |
|---|---:|
| Batch Size | 2 |
| Block Size | 4 |
| Embedding Dimension | 12 |
| Number of Heads | 3 |
| Head Size | 4 |
| Dropout | 0.2 |

### Input Shape

[B, T, C]

[2, 4, 12]

حيث:

- B = Batch Size
- T = Sequence Length
- C = Embedding Dimension

### Individual Head Output

كل رأس يُنتج:

[B, T, Head Size]

[2, 4, 4]

### Concatenation

نقوم بدمج مخرجات الرؤوس على البعد الأخير:

[2, 4, 4] + [2, 4, 4] + [2, 4, 4]

الناتج:

[2, 4, 12]

في PyTorch نستخدم:

`torch.cat(outputs, dim=-1)`

### Projection Layer

تستقبل Projection Layer:

[2, 4, 12]

وتُنتج:

[2, 4, 12]

تقوم هذه الطبقة بدمج المعلومات الناتجة من الرؤوس من خلال طبقة Linear قابلة للتعلم.

---

## 5. Independent Attention Heads

كل Attention Head يمتلك أوزانه الخاصة:

- Query Weights
- Key Weights
- Value Weights

وهذا يعني أن الرؤوس لا تشترك في نفس Parameters.

في تنفيذنا استخدمنا:

`nn.ModuleList`

لإنشاء الرؤوس:

`self.heads = nn.ModuleList([...])`

ثم أنشأنا كل رأس بصورة مستقلة.

استقلال الأوزان يسمح لكل رأس بتعلم علاقات مختلفة بين الرموز.

---

## 6. Attention Head Implementation

أنشأنا Class باسم:

`Head`

داخل الملف:

`src/model/multi_head.py`

ويحتوي على:

### Query, Key, Value

استخدمنا ثلاث طبقات Linear:

- `self.query`
- `self.key`
- `self.value`

وكل طبقة تحول Embedding Dimension إلى Head Size.

### Attention Scores

` scores = query @ key.transpose(-2, -1) `

تحسب العلاقة بين Query وKey.

### Scaling

` scores = scores * (key.shape[-1] ** -0.5) `

نقسم على الجذر التربيعي لحجم الرأس لتقليل تضخم القيم.

### Causal Masking

استخدمنا:

`torch.tril`

لإنشاء قناع يمنع كل Token من الاطلاع على الرموز المستقبلية.

### Softmax

`weights = F.softmax(scores, dim=-1)`

لتحويل Attention Scores إلى Attention Weights.

### Attention Dropout

`weights = self.dropout(weights)`

لتطبيق Dropout على Attention Weights أثناء التدريب.

### Weighted Sum

`output = weights @ value`

لحساب التمثيل الناتج من تجميع قيم Value باستخدام Attention Weights.

---

## 7. Multi-Head Attention Implementation

داخل Class:

`MultiHeadAttention`

أنشأنا عدة رؤوس مستقلة باستخدام:

`nn.ModuleList`

ثم نفذنا جميع الرؤوس:

`outputs = [head(x) for head in self.heads]`

بعد ذلك دمجنا المخرجات:

`combined = torch.cat(outputs, dim=-1)`

ثم طبقنا Projection:

`output = self.proj(combined)`

حجم دخل Projection يساوي:

`num_heads * head_size`

وحجم الخرج يساوي:

`n_embd`

وأخيرًا طبقنا Projection Dropout:

`output = self.dropout(output)`

---

## 8. Two Dropout Locations

تعلمنا أن Dropout موجود في موضعين:

### Attention Dropout

يُطبق على Attention Weights داخل كل Head.

الهدف منه تقليل الاعتماد المفرط على بعض علاقات الانتباه.

### Projection Dropout

يُطبق بعد Projection Layer.

الهدف منه المساعدة في تقليل Overfitting بعد دمج معلومات الرؤوس.

### Training vs Evaluation

أثناء التدريب:

`model.train()`

يكون Dropout فعالًا.

أثناء التقييم:

`model.eval()`

يتم تعطيل Dropout.

---

## 9. Gradient Flow

تعلمنا أن النموذج يحتاج إلى Gradients حتى يتمكن من تحديث Parameters أثناء التدريب.

في التجربة استخدمنا:

`loss.backward()`

ثم تحققنا من وصول Gradients إلى:

- Query في Head 1 وHead 2 وHead 3.
- Key في جميع الرؤوس.
- Value في جميع الرؤوس.
- Projection Layer.

استخدمنا:

`parameter.grad`

للتحقق من وجود Gradient.

كما تحققنا من أن القيم:

- موجودة.
- Finite.
- غير صفرية.

وهذا يؤكد أن مسار Backpropagation يعمل في المكونات التي اختبرناها.

---

## 10. Project Files

أضفنا الملفات التالية:

| File | Purpose |
|---|---|
| `src/model/multi_head.py` | تنفيذ Head وMultiHeadAttention |
| `tests/test_multi_head.py` | اختبارات Multi-Head Attention |
| `experiments/single_head_demo.py` | تجربة Single-Head Attention |
| `experiments/multi_head_demo.py` | تجربة Multi-Head Attention |

---

## 11. Testing

أنشأنا سبعة اختبارات:

| Test | Purpose |
|---|---|
| Output Shape | التأكد من أبعاد المخرجات |
| Head Independence | التأكد من استقلال أوزان الرؤوس |
| Single Head Output Shape | التأكد من أبعاد خرج الرأس الواحد |
| Causal Mask Structure | التأكد من بنية Causal Mask |
| Causal Mask Behavior | منع تأثير الرموز المستقبلية على المخرجات السابقة |
| Dropout Training and Evaluation | اختبار سلوك Dropout |
| Gradient Flow | التأكد من وصول Gradients |

### Test Results

تم تنفيذ:

`python -m pytest -v tests/test_multi_head.py`

النتيجة:

**7 passed**

ثم نفذنا اختبارات المشروع بالكامل:

`python -m pytest -v`

النتيجة:

**17 passed in 7.96s**

التفصيل:

- Character Tokenizer: 10 Tests Passed
- Multi-Head Attention: 7 Tests Passed
- Failed Tests: 0

---

## 12. Important Technical Notes

### Projection Input Dimension

استخدمنا:

`nn.Linear(num_heads * head_size, n_embd)`

لأن Concatenation ينتج:

`num_heads * head_size`

ويجب أن يتوافق حجم دخل Projection مع هذا الناتج.

### Running Pytest

واجهنا مشكلة:

`ModuleNotFoundError: No module named 'src'`

عند تشغيل:

`pytest -v`

ونجح تشغيل الاختبارات باستخدام:

`python -m pytest -v`

لذلك اعتمدنا الطريقة الثانية في تشغيل اختبارات المشروع.

---

## 13. Lesson Summary

في هذا الدرس تعلمنا كيف نطور Single-Head Attention إلى Multi-Head Attention.

أصبح النموذج قادرًا على استخدام عدة رؤوس مستقلة لمعالجة العلاقات بين الرموز.

وتعلمنا أهمية:

- Independent Attention Heads
- Concatenation
- Projection Layer
- Attention Dropout
- Projection Dropout
- Gradient Flow

كما تحققنا من سلامة التنفيذ باستخدام Pytest.

**Lesson 06 Status: Completed**

**Tests: 17/17 Passed**

---

## 14. Next Lesson

بعد إغلاق هذا الدرس، سنراجع اكتمال توثيق الدروس السابقة، ثم نحدد الخطوة التالية في بناء Transformer وفق التسلسل المعماري للمشروع.

لن نبدأ أي مكون معماري جديد قبل التأكد من ترابط المفاهيم السابقة واكتمال توثيقها.

