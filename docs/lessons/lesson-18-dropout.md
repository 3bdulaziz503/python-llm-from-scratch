# Lesson 18 — Dropout: Regularization and Generalization

## أهداف الدرس

بعد إكمال هذا الدرس، ستكون قادراً على:

1. فهم مفهوم `Overfitting` و`Generalization`.
2. فهم طريقة عمل `Dropout` ودوره في تقليل Overfitting.
3. معرفة الفرق بين `model.train()` و`model.eval()` عند استخدام Dropout.
4. التحكم في Dropout probability من خلال CLI.
5. فهم أثر Dropout على `Training Loss` و`Validation Loss`.
6. إجراء تجارب مقارنة على البيانات الإنجليزية والعربية.
7. فهم أهمية `Reproducibility` وفصل Random Generators.
8. اختبار التغييرات وتوثيق النتائج.

---

## Part 1 — Understanding Overfitting and Generalization

### 1.1 What is Overfitting?

يحدث `Overfitting` عندما يتعلم النموذج تفاصيل وأمثلة بيانات التدريب بدرجة كبيرة، لكنه لا يستطيع تعميم ما تعلمه على بيانات جديدة.

بمعنى آخر:

- Training Loss ينخفض.
- Validation Loss قد يتوقف عن التحسن أو يبدأ بالارتفاع.
- النموذج يصبح جيداً في بيانات التدريب، لكنه لا يقدم الأداء نفسه على بيانات لم يرها سابقاً.

### 1.2 What is Generalization?

`Generalization` هي قدرة النموذج على استخدام ما تعلمه لإنتاج تنبؤات جيدة على بيانات جديدة.

الهدف ليس فقط تقليل Training Loss، بل بناء نموذج يستطيع التعامل مع بيانات خارج مجموعة التدريب.

### 1.3 Training Loss vs Validation Loss

| Metric | What it measures |
|---|---|
| Training Loss | أداء النموذج على بيانات التدريب |
| Validation Loss | أداء النموذج على بيانات التحقق |
| Generalization Gap | الفرق بين Training Loss وValidation Loss |

يمكن حساب Generalization Gap باستخدام:

```python
generalization_gap = validation_loss - training_loss
```

القيمة الموجبة تعني أن Validation Loss أعلى من Training Loss، لكن يجب تفسيرها مع سياق التجربة، وليس باعتبارها دليلاً منفرداً على Overfitting.

---

## Part 2 — Understanding Dropout

### 2.1 What is Dropout?

`Dropout` هي تقنية من تقنيات `Regularization`.

أثناء التدريب، تقوم بتصفير بعض القيم في Activations بصورة عشوائية.

مثلاً، عند استخدام:

```python
dropout = nn.Dropout(p=0.2)
```

فإن احتمال تصفير كل عنصر هو 20%.

لا يعني ذلك حذف 20% من أوزان النموذج؛ بل تعطيل بعض Activations مؤقتاً أثناء التدريب.

### 2.2 Why Do We Use Dropout?

الفكرة هي منع النموذج من الاعتماد المفرط على مجموعة محددة من الوحدات أثناء التدريب.

وهذا يساعد على تقليل الاعتماد على أنماط محدودة وتحسين Generalization في بعض الحالات.

لكن Dropout ليس ضماناً لتحسين النتائج؛ فإذا كان النموذج لا يعاني من Overfitting، فقد تؤدي زيادة Dropout إلى جعل التعلم أصعب.

### 2.3 Dropout Probability

| Dropout | Meaning |
|---|---|
| 0.0 | تعطيل Dropout |
| 0.1 | احتمال تصفير 10% من Activations |
| 0.2 | احتمال تصفير 20% من Activations |
| 0.5 | احتمال تصفير 50% من Activations |

زيادة Dropout تعني Regularization أقوى، لكنها قد تؤدي أيضاً إلى Underfitting إذا كانت مرتفعة أكثر من اللازم.

### 2.4 Dropout During Training and Evaluation

في PyTorch:

```python
model.train()
```

يفعّل Dropout.

أما:

```python
model.eval()
```

فيعطّل Dropout ويجعل طبقات Dropout تمرر القيم دون إسقاط عشوائي.

ملاحظة مهمة:

```python
with torch.no_grad():
```

يوقف حساب Gradients، لكنه لا يعطّل Dropout.

لذلك نحتاج إلى `model.eval()` عند تقييم النموذج أو توليد النصوص.

---

## Part 3 — Dropout in Our GPT Architecture

راجعنا ملفات النموذج لتحديد مواضع تطبيق Dropout.

### 3.1 Multi-Head Attention

في `src/model/multi_head.py`:

يُستخدم Dropout في موضعين:

1. Attention Weights بعد Softmax.
2. Output Projection بعد دمج Attention Heads.

### 3.2 Feed Forward Network

في `src/model/transformer_block.py`:

يُطبق Dropout بعد الطبقة الخطية الثانية في Feed Forward Network.

### 3.3 Dropout Locations

| Component | Dropout Location |
|---|---|
| Attention Head | Attention Weights |
| Multi-Head Attention | Output Projection |
| Feed Forward | Output Projection |
| Token Embeddings | No Dropout |
| Positional Embeddings | No Dropout |

لم نضف مواضع Dropout جديدة إلى Architecture؛ استخدمنا المواضع الموجودة مسبقاً.

### 3.4 Model Configuration

في `src/model/gpt.py` يتم تمرير Dropout probability إلى Transformer Blocks.

وبذلك يمكن التحكم في قيمة Dropout من إعدادات التدريب دون تغيير بنية النموذج.

---

## Part 4 — Integrating Dropout into Training

### 4.1 Adding the CLI Argument

أضفنا إلى `src/training/train_gpt.py`:

```python
parser.add_argument(
    "--dropout",
    type=float,
    default=0.1,
    help=(
        "Dropout probability. "
        "Must be greater than or equal to 0 and less than 1."
    ),
)
```

أصبحت قيمة Dropout قابلة للتغيير من سطر الأوامر.

### 4.2 Validating Dropout

يجب أن تكون القيمة:

\[
0 \leq p < 1
\]

أضفنا التحقق التالي:

```python
if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
    raise ValueError(
        "Dropout must be finite and between 0 (inclusive) and 1 (exclusive)."
    )
```

هذا يمنع القيم غير الصالحة مثل:

- Negative values.
- Values greater than or equal to 1.
- NaN.
- Infinity.

### 4.3 Using Dropout

```python
dropout = args.dropout
```

ثم تُمرر القيمة إلى GPT model عند إنشائه.

كما أضفنا Dropout إلى Training Metrics حتى يمكن معرفة القيمة المستخدمة في كل تجربة.

### 4.4 Running Experiments

مثال لتشغيل تجربة باستخدام Dropout بقيمة 0.2:

```powershell
python -m src.training.train_gpt --name lesson18_dropout_02 --dropout 0.2 --max-iters 1000 --scheduler-t-max 1000
```

ولتعطيل Dropout:

```powershell
python -m src.training.train_gpt --name lesson18_dropout_00 --dropout 0.0 --max-iters 1000 --scheduler-t-max 1000
```

---

## Part 5 — Reproducibility and Random Generators

### 5.1 Why Reproducibility Matters

أثناء التدريب، نستخدم Random Sampling لاختيار Batches من البيانات.

إذا أردنا مقارنة تجربتين، فمن المهم التحكم في مصادر العشوائية قدر الإمكان.

استخدام:

```python
torch.manual_seed(42)
```

يضبط الحالة العشوائية العامة في PyTorch، لكنه لا يوفر عزلاً مستقلاً بين جميع عمليات Sampling.

### 5.2 Independent Random Generators

أضفنا إلى `get_batch()` معاملًا اختيارياً:

```python
def get_batch(
    data,
    batch_size,
    block_size,
    generator=None
):
```

ثم مررناه إلى:

```python
ix = torch.randint(
    len(data) - block_size,
    (batch_size,),
    generator=generator
)
```

عند عدم تمرير Generator، يستمر السلوك القديم.

### 5.3 Separate Seeds

استخدمنا أربع بذور:

| Generator | Seed | Purpose |
|---|---:|---|
| Random Seed | 42 | General PyTorch randomness |
| Training Batch Seed | 42 | Training batch sampling |
| Evaluation Training Seed | 43 | Evaluation on training data |
| Evaluation Validation Seed | 44 | Evaluation on validation data |

أنشأنا مولدات مستقلة:

```python
train_generator = torch.Generator(
    device=train_data.device
).manual_seed(train_batch_seed)

eval_train_generator = torch.Generator(
    device=train_data.device
).manual_seed(eval_train_seed)

eval_val_generator = torch.Generator(
    device=val_data.device
).manual_seed(eval_val_seed)
```

### 5.4 Why Separate Evaluation Generators?

قبل هذا التعديل، كانت عمليات Evaluation تستخدم العشوائية العامة نفسها التي يعتمد عليها التدريب.

أصبح لكل من Training وEvaluation مسار عشوائي مستقل.

وهذا يمنع تقييم النموذج من استهلاك تسلسل العشوائية المخصص لاختيار Training Batches.

ملاحظة: كل Generator يحتفظ بحالته ويتقدم مع الاستخدام. لذلك تتطلب إعادة إنتاج النتائج الحفاظ على ترتيب عمليات التقييم وعدد مرات تنفيذها، بالإضافة إلى تثبيت بقية إعدادات التجربة.

---

## Part 6 — Experimental Setup

أجرينا تجارب على مجموعتين من البيانات:

- English: Tiny Shakespeare.
- Arabic: Arabic Text Dataset.

### 6.1 Shared Configuration

| Parameter | Value |
|---|---:|
| Tokenizer | Character |
| Block Size | 8 |
| Batch Size | 16 |
| Embedding Dimension | 12 |
| Attention Heads | 3 |
| Transformer Layers | 4 |
| Maximum Iterations | 1000 |
| Evaluation Interval | 100 |
| Evaluation Iterations | 10 |
| Learning Rate | 0.001 |
| Scheduler | Cosine |
| Scheduler T-Max | 1000 |
| Minimum Learning Rate | 0.0001 |
| Weight Decay | 0.01 |
| Early Stopping | Disabled |
| Gradient Clipping | Disabled |
| Random Seed | 42 |
| Training Batch Seed | 42 |
| Evaluation Batch Seed | 43 |

### 6.2 Dropout Values

اختبرنا ثلاث قيم:

- Dropout = 0.0
- Dropout = 0.1
- Dropout = 0.2

تم تدريب كل إعداد لمدة 1000 Iterations.

ملاحظة: تجارب المقارنة الأساسية أُجريت قبل فصل Evaluation Generators في التعديل اللاحق. لذلك لا ينبغي اعتبار تجربة RNG smoke test اللاحقة إعادةً لهذه التجارب أو خلط نتائجها بها.

---

## Part 7 — English Experiment Results

### 7.1 Quantitative Results

| Metric | Dropout 0.0 | Dropout 0.1 | Dropout 0.2 |
|---|---:|---:|---:|
| Final Training Loss | 2.6846 | 2.7311 | 2.7657 |
| Final Validation Loss | 2.7002 | 2.7576 | 2.8022 |
| Best Validation Loss | 2.6935 | 2.7474 | 2.7893 |
| Best Iteration | 900 | 900 | 900 |
| Mean Gradient Norm | 0.6613 | 0.5800 | 0.5555 |
| Max Gradient Norm | 1.3727 | 0.9293 | 0.9616 |
| Training Time | 14.92 s | 15.73 s | 15.71 s |

### 7.2 Generalization Gap

باستخدام Final Loss:

| Dropout | Validation - Training |
|---|---:|
| 0.0 | 0.0156 |
| 0.1 | 0.0265 |
| 0.2 | 0.0365 |

في هذه التجربة، لم يظهر دليل قوي على Overfitting شديد.

كما أن زيادة Dropout لم تؤدِّ إلى تحسين Validation Loss.

### 7.3 Interpretation

أفضل Best Validation Loss كان عند:

```text
Dropout = 0.0
Best Validation Loss = 2.6935
```

ثم Dropout 0.1، ثم Dropout 0.2.

انخفاض Gradient Norm مع زيادة Dropout ملاحظة تجريبية في هذه الإعدادات، ولا يكفي وحده لإثبات تحسن Generalization.

---

## Part 8 — Arabic Experiment Results

### 8.1 Dataset Information

| Dataset | Tokens |
|---|---:|
| Training | 6,188,688 |
| Validation | 687,632 |
| Character Vocabulary | 657 |
| Model Parameters | 23,937 |

### 8.2 Quantitative Results

| Metric | Dropout 0.0 | Dropout 0.1 | Dropout 0.2 |
|---|---:|---:|---:|
| Final Training Loss | 2.9356 | 2.9595 | 2.9785 |
| Final Validation Loss | 2.9043 | 2.9322 | 2.9496 |
| Best Validation Loss | 2.9001 | 2.9259 | 2.9444 |
| Best Iteration | 800 | 900 | 900 |
| Mean Gradient Norm | 0.5870 | 0.5536 | 0.5446 |
| Max Gradient Norm | 1.1077 | 1.1016 | 1.0970 |
| Training Time | 14.60 s | 16.49 s | 15.79 s |

### 8.3 Interpretation

أفضل نتيجة كانت:

```text
Dropout = 0.0
Best Validation Loss = 2.9001
Best Iteration = 800
```

في هذه التجارب أيضاً، أدت زيادة Dropout إلى ارتفاع Best Validation Loss.

ومن المهم ملاحظة أن Validation Loss كان أقل من Training Loss في النتائج النهائية، لذلك لا يصح تفسير هذه النتائج على أنها دليل مباشر على Overfitting.

---

## Part 9 — Generated Text Comparison

لم نكتفِ بمقارنة Loss؛ بل اختبرنا جودة النصوص المولّدة أيضاً.

### 9.1 English Generation

أنشأنا:

`experiments/compare_dropout_text.py`

واستخدمنا ثلاثة Checkpoints:

- `lesson18_dropout_00_best.pt`
- `lesson18_dropout_01_best.pt`
- `lesson18_dropout_02_best.pt`

اعتمدت المقارنة على Prompts الموجودة في تجربة Lesson 16، مع Random Generation وGreedy Generation.

النتائج:

- Random Generation أنتج نصوصاً غير مترابطة إلى حد كبير.
- Greedy Generation أظهر تكراراً واضحاً لعبارات مثل `the the the`.
- لم يظهر تحسن نوعي واضح عند زيادة Dropout.

### 9.2 Arabic Generation

أنشأنا:

`experiments/compare_arabic_dropout_text.py`

واستخدمنا Prompt:

```text
في
```

النتائج:

- Random Generation احتوى على رموز ومقاطع من مجموعات Unicode مختلفة، ولم ينتج نصاً عربياً مترابطاً.
- Greedy Generation أظهر تكراراً واضحاً لمقاطع مثل `في الالا`.
- لم يظهر تحسن نوعي واضح بين قيم Dropout.

### 9.3 Important Observation

انخفاض Validation Loss لا يعني بالضرورة أن النص المولّد أصبح جيداً أو مترابطاً.

يجب الجمع بين:

1. Quantitative Metrics.
2. Generated Text Quality.
3. Experimental Configuration.
4. Consistency across experiments.

كما أن نتائج هذه التجارب القصيرة لا تكفي للحكم على القدرة النهائية للنموذج في إنتاج نصوص متماسكة.

---

## Part 10 — Automated Tests

أضفنا اختبارات للتحقق من سلوك Dropout وReproducibility.

### 10.1 GPT Dropout Tests

في `tests/test_gpt.py`:

- `test_gpt_dropout_active_during_training`
- `test_gpt_dropout_disabled_during_evaluation`

الاختبار الأول يتحقق من أن المخرجات تختلف عند تكرار Forward Pass أثناء التدريب.

والاختبار الثاني يتحقق من ثبات المخرجات عند استخدام Evaluation Mode.

### 10.2 Batch Reproducibility Test

في `tests/test_batching.py`:

- `test_get_batch_reproducibility_with_generator`

يتحقق من أن مولدين مستقلين يحملان Seed نفسه ينتجان Batches متطابقة، حتى بعد تغيير Global Random State.

### 10.3 Test Results

شغّلنا الاختبارات المركزة أولاً:

```powershell
python -m pytest -v tests/test_batching.py tests/test_gpt.py
```

النتيجة:

```text
17 passed
```

ثم شغّلنا كامل الاختبارات:

```powershell
python -m pytest -v
```

النتيجة النهائية:

```text
139 passed in 137.48s
```

لم تفشل أي من الاختبارات.

---

## Part 11 — Final Conclusions

### 11.1 What Did We Learn?

1. Dropout تقنية Regularization تعمل أثناء Training Mode.
2. `model.eval()` يعطّل Dropout أثناء التقييم والتوليد.
3. زيادة Dropout ليست دائماً أفضل.
4. اختيار Dropout probability يعتمد على طبيعة البيانات والنموذج.
5. Validation Loss وGenerated Text Quality يقيسان جوانب مختلفة من الأداء.
6. فصل Random Generators يجعل Sampling أكثر قابلية للتحكم وإعادة الإنتاج.
7. الاختبارات تساعد على التأكد من أن التغييرات لا تكسر الوظائف السابقة.

### 11.2 Experimental Conclusion

في التجارب التي نفذناها:

- English: Dropout 0.0 حقق أفضل Validation Loss.
- Arabic: Dropout 0.0 حقق أفضل Validation Loss.
- زيادة Dropout إلى 0.1 أو 0.2 لم تحسن النتائج في هذه الإعدادات.
- النصوص المولدة بقيت ضعيفة وغير مترابطة في جميع الإعدادات.

هذه نتيجة خاصة بالتجارب الحالية، ولا تعني أن Dropout غير مفيد في نماذج أو إعدادات أخرى.

### 11.3 Files Modified or Added

| File | Purpose |
|---|---|
| `src/data/batching.py` | دعم Generator مستقل في Batch Sampling |
| `src/training/train_gpt.py` | Dropout CLI والتحكم في Random Generators |
| `tests/test_batching.py` | اختبار Reproducibility |
| `tests/test_gpt.py` | اختبارات Dropout في Training وEvaluation |
| `experiments/compare_dropout_text.py` | مقارنة النصوص الإنجليزية |
| `experiments/compare_arabic_dropout_text.py` | مقارنة النصوص العربية |
| `reports/lesson18_dropout_text_comparison.json` | نتائج توليد النصوص الإنجليزية |
| `reports/lesson18_arabic_dropout_text_comparison.json` | نتائج توليد النصوص العربية |

توجد أيضاً CSV Reports للتدريب والمقاييس الخاصة بالتجارب الثلاث لكل لغة.

---

## Checkpoint — Lesson 18 Completed

- [x] Understanding Overfitting and Generalization
- [x] Understanding Dropout
- [x] Reviewing Dropout Locations in GPT
- [x] Adding Dropout CLI Argument
- [x] Validating Dropout Probability
- [x] Reproducible Batch Sampling
- [x] Independent Random Generators
- [x] English Dropout Experiments
- [x] Arabic Dropout Experiments
- [x] Generated Text Comparison
- [x] Automated Tests
- [x] Full Test Suite: 139 Passed

**Next Step:** Review documentation, select the exact Lesson 18 files for Git, then commit and push the completed lesson.