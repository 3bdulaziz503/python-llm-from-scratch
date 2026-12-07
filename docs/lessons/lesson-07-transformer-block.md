# Lesson 07: Building a Transformer Block

## 1. Lesson Objectives

في هذا الدرس انتقلنا من دراسة المكونات الفردية في Transformer Architecture إلى دمجها معًا لبناء Transformer Block.

تعلمنا كيف تتعاون المكونات التالية داخل كتلة واحدة:

- Layer Normalization.
- Residual Connections.
- Feed Forward Network.
- Dropout.
- Multi-Head Attention.

بنهاية الدرس أصبحنا قادرين على:

- فهم دور كل مكوّن داخل Transformer Block.
- فهم بنية Pre-LayerNorm المستخدمة في GPT.
- إنشاء Feed Forward Network باستخدام PyTorch.
- فهم كيفية عمل Residual Connections.
- تطبيق Dropout في التدريب والتقييم.
- دمج Multi-Head Attention وFeed Forward داخل Transformer Block.
- اختبار Transformer Block باستخدام Pytest.

---

## 2. What is a Transformer Block?

Transformer Block هي وحدة أساسية في بنية Transformer.

تجمع هذه الوحدة بين Attention وFeed Forward Network، بالإضافة إلى Layer Normalization وResidual Connections.

الفكرة الأساسية هي معالجة تمثيلات Tokens على مرحلتين:

1. Attention: تسمح لكل Token بالاستفادة من المعلومات الموجودة في Tokens السابقة والحالية.
2. Feed Forward: تطبق تحويلات غير خطية على تمثيل كل Token بصورة مستقلة.

نستخدم Residual Connections للمحافظة على مسار مباشر للمعلومات، وLayer Normalization للمساعدة في استقرار عملية التدريب.

يمكن بناء النموذج النهائي بتكديس عدة Transformer Blocks متتالية.

---

## 3. Transformer Block Architecture

في هذا المشروع استخدمنا بنية Pre-LayerNorm.

تتكون من مرحلتين أساسيتين:

### First Sub-Block: Multi-Head Attention

الترتيب:

1. Input.
2. Layer Normalization.
3. Multi-Head Attention.
4. Residual Connection.

المعادلة:

`x = x + Attention(LayerNorm(x))`

### Second Sub-Block: Feed Forward Network

الترتيب:

1. Layer Normalization.
2. Feed Forward Network.
3. Residual Connection.

المعادلة:

`x = x + FeedForward(LayerNorm(x))`

الكود النهائي:

```python
def forward(self, x):

    x = x + self.attention(self.ln1(x))

    x = x + self.feed_forward(self.ln2(x))

    return x
```

### Why Pre-LayerNorm?

في Pre-LayerNorm نطبق Layer Normalization قبل كل Sub-Layer.

أي أننا نطبع المدخلات قبل تمريرها إلى Attention أو Feed Forward Network.

تساعد هذه البنية على تحسين استقرار تدفق Gradients أثناء تدريب الشبكات العميقة.

ملاحظة: هذا الدرس يبني Transformer Block فقط، ولا ينشئ النموذج الكامل أو Final Layer Normalization الخاص بالنموذج.

---

## 4. Layer Normalization

Layer Normalization تعمل على تنظيم القيم داخل تمثيل كل Token.

إذا كان شكل الإدخال:

`[Batch, Sequence, Embedding]`

فإن Layer Normalization تطبق التطبيع على البعد الأخير `Embedding`.

مثال:

`[3, 5, 16]`

لدينا:

- 3 عينات.
- 5 Tokens في كل عينة.
- 16 قيمة لكل Token.

بالتالي يتم تطبيع كل Token بصورة مستقلة باستخدام قيمه الست عشرة.

### Mathematical Formula

حساب المتوسط:

`mean = sum(x) / N`

حساب التباين:

`variance = sum((x - mean)^2) / N`

التطبيع:

`normalized = (x - mean) / sqrt(variance + epsilon)`

ثم تطبيق المعاملات القابلة للتعلم:

`output = normalized * gamma + beta`

### PyTorch Implementation

```python
layer_norm = nn.LayerNorm(n_embd)

output = layer_norm(x)
```

استخدمنا:

```python
nn.LayerNorm(n_embd)
```

لأننا نريد تطبيع آخر بُعد، وهو Embedding Dimension.

### Experiment

أنشأنا:

- Batch Size = 3
- Sequence Length = 5
- Embedding Dimension = 16

شكل الإدخال:

`[3, 5, 16]`

شكل الخرج:

`[3, 5, 16]`

نتيجة التجربة:

- Mean بعد التطبيع قريب من صفر.
- Standard Deviation يساوي تقريبًا 1 عند استخدام `unbiased=False` في حساب الانحراف المعياري.

ملف التجربة:

`experiments/layer_norm_demo.py`

---

## 5. Residual Connections

Residual Connection تسمح بإضافة مدخلات الطبقة إلى مخرجاتها.

المعادلة:

`output = x + F(x)`

حيث:

- `x`: المدخل الأصلي.
- `F(x)`: نتيجة الطبقة أو العملية.
- `output`: الناتج بعد الجمع.

### Why Do We Need Residual Connections?

أثناء تدريب الشبكات العميقة، قد تواجه Gradients صعوبة في الانتقال عبر عدد كبير من الطبقات.

تضيف Residual Connection مسارًا مباشرًا يسمح بانتقال المعلومات والتدرجات بصورة أفضل.

باستخدام قاعدة الاشتقاق:

`d(x + F(x))/dx = 1 + dF(x)/dx`

وجود الحد `1` يوفر مسارًا مباشرًا إضافيًا للتدرج.

### Residual Connections in Transformer Block

لدينا اتصالان متبقيان:

الأول بعد Multi-Head Attention:

```python
x = x + self.attention(self.ln1(x))
```

الثاني بعد Feed Forward Network:

```python
x = x + self.feed_forward(self.ln2(x))
```

يجب أن تتطابق أبعاد الطرفين في عملية الجمع.

لذلك صممنا Attention وFeed Forward بحيث يعيدان نفس Embedding Dimension.

ملف التجربة:

`experiments/residual_connection_demo.py`

---

## 6. Feed Forward Network

بعد انتهاء Attention، نمرر التمثيلات إلى Feed Forward Network.

Attention مسؤولة عن دمج المعلومات بين Tokens، بينما FFN تطبق تحويلات على تمثيل كل Token بصورة مستقلة.

تستخدم جميع Tokens الطبقات والأوزان نفسها، لكن تتم معالجة كل Token بشكل مستقل عن الآخرين داخل FFN.

### Architecture

تتكون FFN المستخدمة في هذا المشروع من ثلاث طبقات:

1. Linear Layer.
2. GELU Activation.
3. Linear Layer.

نستخدم Hidden Dimension يساوي أربعة أضعاف Embedding Dimension.

`hidden_dim = 4 * n_embd`

مثال:

إذا كان:

`n_embd = 12`

فإن:

`hidden_dim = 48`

تكون الأبعاد:

```text
Input:          [2, 4, 12]
First Linear:   [2, 4, 48]
GELU:           [2, 4, 48]
Second Linear:  [2, 4, 12]
Output:         [2, 4, 12]
```

### Why GELU?

GELU هي Activation Function غير خطية.

تسمح بإضافة Non-linearity إلى الشبكة، مما يساعدها على تعلم علاقات وتحويلات أكثر تعقيدًا من التحويلات الخطية وحدها.

### PyTorch Implementation

```python
class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        hidden_dim = 4 * n_embd

        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)
```

استخدمنا `nn.Sequential` لتنفيذ الطبقات بالترتيب المحدد.

ملف التجربة:

`experiments/feed_forward_demo.py`

---

## 7. Dropout

Dropout تقنية تستخدم لتقليل Overfitting.

أثناء التدريب، تقوم بتعطيل بعض القيم عشوائيًا في Tensor.

مثال:

```python
dropout = nn.Dropout(p=0.5)
```

تعني أن احتمال تعطيل كل قيمة هو 50%.

إذا كان الإدخال:

```python
x = torch.ones(6)
```

قد يكون الناتج:

```text
tensor([2., 2., 0., 2., 0., 2.])
```

### Why Do Remaining Values Become 2?

PyTorch يستخدم Inverted Dropout.

يقسم القيم المحتفظ بها على احتمال الاحتفاظ بها:

`output = input / (1 - p)`

عند `p = 0.5`:

`1 / (1 - 0.5) = 2`

لذلك تصبح القيم المحتفظ بها 2 بدلًا من 1.

### Training and Evaluation Modes

في وضع التدريب:

```python
model.train()
```

يتم تطبيق Dropout.

في وضع التقييم:

```python
model.eval()
```

يتوقف تأثير Dropout وتُمرر القيم دون تعطيل.

ملاحظة: `eval()` لا يوقف Gradient Tracking تلقائيًا. إذا لم نكن بحاجة إلى حساب التدرجات أثناء الاختبار، نستخدم:

```python
with torch.no_grad():
    output = model(x)
```

ملف التجربة:

`experiments/dropout_demo.py`

---

## 8. Building TransformerBlock

بعد دراسة المكونات السابقة، دمجناها في ملف:

`src/model/transformer_block.py`

يحتوي الملف على كلاسَين:

### FeedForward

مسؤول عن بناء Feed Forward Network.

### TransformerBlock

يجمع:

- MultiHeadAttention.
- FeedForward.
- LayerNorm 1.
- LayerNorm 2.
- Residual Connections.

### Complete Implementation

```python
import torch
import torch.nn as nn

from src.model.multi_head import MultiHeadAttention


class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        hidden_dim = 4 * n_embd

        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        n_embd,
        num_heads,
        head_size,
        block_size,
        dropout
    ):
        super().__init__()

        self.attention = MultiHeadAttention(
            num_heads,
            n_embd,
            head_size,
            block_size,
            dropout
        )

        self.feed_forward = FeedForward(
            n_embd,
            dropout
        )

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x
```

### Important Design Details

استدعاء MultiHeadAttention يطابق المُنشئ الموجود في:

`src/model/multi_head.py`

المعاملات هي:

- `num_heads`
- `n_embd`
- `head_size`
- `block_size`
- `dropout`

لم نعد كتابة Multi-Head Attention؛ بل أعدنا استخدام الكلاس الذي أنشأناه واختبرناه في الدرس السادس.

كذلك تحتوي Multi-Head Attention على Dropout خاص بأوزان Attention وDropout بعد Projection Layer.

وتحتوي FeedForward على Dropout بعد الطبقة الخطية الأخيرة.

---

## 9. Transformer Block Experiment

أنشأنا تجربة عملية في:

`experiments/transformer_block_demo.py`

استخدمنا الإعدادات التالية:

```python
batch_size = 2
sequence_length = 4

n_embd = 12
num_heads = 3
head_size = 4

block_size = 8
dropout = 0.2
```

تم إنشاء Transformer Block وتشغيله في وضع التقييم:

```python
transformer_block.eval()

with torch.no_grad():
    output = transformer_block(x)
```

### Experiment Results

شكل الإدخال:

`torch.Size([2, 4, 12])`

شكل الخرج:

`torch.Size([2, 4, 12])`

نتيجة التحقق:

```text
Input and Output Shapes Match: True
```

تغيرت قيم أول Token بعد مروره عبر Transformer Block، بينما بقي شكل التمثيل كما هو.

وهذا يؤكد أن الكتلة تعالج التمثيلات دون تغيير عدد Tokens أو Embedding Dimension.

ملف التجربة:

`experiments/transformer_block_demo.py`

---

## 10. Unit Testing

أنشأنا ملف الاختبارات:

`tests/test_transformer_block.py`

يتضمن الاختبارات التالية:

### Test 1: Output Shape

التحقق من أن شكل الخرج يساوي شكل الإدخال.

### Test 2: Different Sequence Lengths

استخدمنا `pytest.mark.parametrize` لاختبار ثلاثة أشكال:

- `[1, 1, 12]`
- `[2, 4, 12]`
- `[3, 8, 12]`

جميع الأطوال ضمن `block_size = 8`.

### Test 3: Finite Output

استخدمنا:

```python
torch.isfinite(output).all()
```

للتأكد من عدم وجود قيم `NaN` أو `Inf`.

### Test 4: Evaluation Determinism

شغلنا النموذج مرتين في وضع `eval()` على الإدخال نفسه، ثم تحققنا من تطابق النتائج باستخدام:

```python
torch.allclose(output_1, output_2)
```

### Transformer Block Test Results

```text
6 passed in 2.99s
```

### Full Project Test Results

شغلنا جميع اختبارات المشروع:

```powershell
python -m pytest -v
```

النتيجة:

```text
23 passed in 6.91s
```

توزيع الاختبارات:

| Test File | Passed |
|---|---:|
| test_character_tokenizer.py | 10 |
| test_multi_head.py | 7 |
| test_transformer_block.py | 6 |
| Total | 23 |

جميع الاختبارات نجحت.

---

## 11. Project Files Created

### Model

```text
src/model/transformer_block.py
```

### Experiments

```text
experiments/
    layer_norm_demo.py
    residual_connection_demo.py
    feed_forward_demo.py
    dropout_demo.py
    transformer_block_demo.py
```

### Tests

```text
tests/
    test_transformer_block.py
```

### Documentation

```text
docs/lessons/lesson-07-transformer-block.md
```

---

## 12. Key Takeaways

في هذا الدرس تعلمنا أن Transformer Block ليست مكوّنًا منفردًا، بل مجموعة من المكونات التي تعمل معًا.

أهم الأفكار:

1. LayerNorm تطبق التطبيع على Embedding Dimension لكل Token.
2. Multi-Head Attention تدمج المعلومات بين Tokens.
3. Feed Forward Network تعالج كل Token بصورة مستقلة.
4. GELU تضيف Non-linearity.
5. Residual Connections تحافظ على مسار مباشر للمعلومات والتدرجات.
6. Dropout تساعد في تقليل Overfitting أثناء التدريب.
7. Pre-LayerNorm تطبق LayerNorm قبل كل Sub-Layer.
8. Transformer Block تحافظ على شكل الإدخال والخرج.

**Final Result:**

نجحنا في بناء Transformer Block باستخدام PyTorch، وأكدنا صحة التنفيذ من خلال تجربة عملية واختبارات وحدة.

---

## 13. Next Lesson

بعد إكمال Transformer Block، أصبح لدينا المكوّن الأساسي الذي يمكن تكراره لبناء نموذج GPT.

في الدرس القادم سننتقل إلى الخطوة التالية في بناء GPT، وهي دراسة كيفية تجميع مكونات النموذج حول Transformer Blocks، مع فهم دور Token Embeddings وPositional Embeddings وكيفية إعداد مدخلات النموذج.