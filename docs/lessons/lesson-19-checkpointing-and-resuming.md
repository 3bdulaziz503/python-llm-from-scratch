# Lesson 19 — Checkpointing and Resuming GPT Training

## أهداف الدرس

بعد إكمال هذا الدرس، ستكون قادراً على:

1. فهم مفهوم `Checkpointing` وأهميته أثناء تدريب نماذج GPT.
2. فهم الفرق بين `Best Checkpoint` و`Latest Checkpoint`.
3. حفظ واستعادة حالة `Model` و`Optimizer` و`Scheduler`.
4. حفظ واستعادة `Random Number Generator (RNG) State`.
5. استكمال التدريب باستخدام `Resume Training` دون إعادة الخطوات السابقة.
6. الحفاظ على التوافق مع صيغة Checkpoints المستخدمة في الدروس السابقة.
7. اختبار الحفظ والاستعادة باستخدام Unit Tests وتجربة تدريب فعلية.
8. التحقق من أن استكمال التدريب يحافظ على حالة التدريب السابقة.

---

## Part 1 — Understanding Checkpointing

### 1.1 What is a Checkpoint?

`Checkpoint` هو ملف يحتوي على معلومات محفوظة عن حالة النموذج أثناء التدريب.

بدلاً من الاعتماد على استمرار جلسة التدريب دون انقطاع، نستطيع حفظ حالة التدريب واستعادتها لاحقاً.

هذا مفيد عندما:

- يستغرق التدريب وقتاً طويلاً.
- يتوقف التدريب بسبب إغلاق البرنامج أو انقطاع الكهرباء.
- نحتاج إلى إيقاف التدريب واستكماله لاحقاً.
- نريد الاحتفاظ بأفضل نسخة من النموذج أثناء التدريب.

في PyTorch، يمكن حفظ أوزان النموذج باستخدام:

```python
torch.save(model.state_dict(), "model.pt")
```

لكن حفظ Model Weights وحدها لا يكفي لاستكمال التدريب من النقطة نفسها؛ نحتاج أيضاً إلى حالة Optimizer وScheduler وغيرها من المعلومات.

### 1.2 Model Weights vs Training State

هناك فرق مهم بين حفظ النموذج وحفظ حالة التدريب.

| Component | Purpose |
|---|---|
| Model State | أوزان النموذج وحالته الداخلية |
| Optimizer State | معلومات Optimizer اللازمة لاستكمال التحديثات |
| Scheduler State | حالة Learning Rate Scheduler |
| Training State | عدد خطوات التدريب والتاريخ وأفضل النتائج |
| RNG State | حالة مولدات الأرقام العشوائية |
| Config | إعدادات النموذج والتدريب |
| Tokenizer | معلومات Tokenizer المستخدمة مع النموذج |

إذا حفظنا Model State فقط، نستطيع تحميل الأوزان، لكننا لا نستعيد بالضرورة نفس مسار التدريب.

### 1.3 Why Save the Optimizer State?

يحتفظ Optimizer مثل `AdamW` بمعلومات إضافية عن Gradients السابقة، مثل Moving Averages.

هذه المعلومات تؤثر على تحديث الأوزان في الخطوات التالية.

لذلك، عند استكمال التدريب، نحتاج إلى استعادة:

```python
optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)
```

دون ذلك سيبدأ Optimizer بحالة جديدة، حتى لو بدأ Model بالأوزان القديمة.

---

## Part 2 — Best Checkpoint vs Latest Checkpoint

### 2.1 Best Checkpoint

`Best Checkpoint` يحتفظ بأفضل نسخة من النموذج وفقاً لمعيار محدد.

في مشروعنا نستخدم `Validation Loss`.

كلما تحسنت Validation Loss، نحفظ نسخة جديدة من Best Checkpoint.

اسم الملف:

```text
*_best.pt
```

الهدف منه هو الاحتفاظ بأفضل نموذج حقق نتيجة على Validation Dataset.

### 2.2 Latest Checkpoint

`Latest Checkpoint` يحتفظ بأحدث حالة تدريب، وليس بالضرورة بأفضل نتيجة.

اسم الملف:

```text
*_latest.pt
```

نحتاج إليه لاستكمال التدريب من آخر نقطة محفوظة.

على سبيل المثال:

| Checkpoint | Purpose |
|---|---|
| `experiment_best.pt` | أفضل Model وفقاً لـ Validation Loss |
| `experiment_latest.pt` | أحدث حالة كاملة للتدريب |

قد يكون Latest Checkpoint أحدث من Best Checkpoint، لكن Validation Loss فيه أسوأ.

### 2.3 Why Do We Need Both?

لأن لكل ملف هدفاً مختلفاً:

- Best: اختيار النموذج الأفضل للتقييم والتوليد.
- Latest: استكمال التدريب دون فقدان الخطوات التي تم تنفيذها.

من المهم عدم استبدال Best Checkpoint بـ Latest Checkpoint؛ فذلك قد يؤدي إلى فقدان أفضل نسخة من النموذج.

---

## Part 3 — Understanding the Checkpoint Structure

### 3.1 Complete Training Checkpoint

أضفنا نظاماً لحفظ حالة التدريب الكاملة باستخدام:

```python
save_checkpoint()
```

واستعادتها باستخدام:

```python
load_checkpoint()
```

في الملف:

```text
src/training/checkpointing.py
```

يحتوي Latest Checkpoint على المعلومات التالية:

| Key | Description |
|---|---|
| `format_version` | إصدار تنسيق Checkpoint |
| `model_state_dict` | حالة Model |
| `optimizer_state_dict` | حالة Optimizer |
| `scheduler_state_dict` | حالة Scheduler |
| `training_state` | معلومات تقدم التدريب |
| `rng_state` | حالات Random Generators |
| `config` | إعدادات التدريب والنموذج |
| `tokenizer` | معلومات Tokenizer |

### 3.2 Training State

يحتوي `training_state` على معلومات تساعدنا على استكمال التدريب، ومنها:

- `next_iteration`
- `training_steps`
- `training_history`
- `best_val_loss`
- `best_iteration`
- `patience_counter`
- `early_stopping_triggered`
- `total_gradient_norm`
- `max_gradient_norm`
- `training_elapsed_time`

هذه المعلومات مهمة حتى لا نبدأ حسابات التدريب من الصفر بعد الاستعادة.

### 3.3 Why Save RNG State?

يعتمد التدريب على عمليات عشوائية متعددة، مثل:

- Random Batch Sampling.
- Dropout.
- عمليات عشوائية أخرى داخل PyTorch.

إذا لم نحفظ RNG State، فقد تختلف النتائج بعد استكمال التدريب.

لذلك نحفظ ونستعيد حالات Random Generators المستخدمة في المشروع.

لدينا مولدات مستقلة:

```python
generators = {
    "train": train_generator,
    "eval_train": eval_train_generator,
    "eval_val": eval_val_generator,
}
```

يساعد هذا الفصل على جعل التدريب والتقييم أكثر قابلية لإعادة الإنتاج.

---

## Part 4 — Integrating Checkpointing into GPT Training

### 4.1 Importing Checkpoint Functions

أضفنا وظائف الحفظ والاستعادة إلى:

```text
src/training/train_gpt.py
```

باستخدام:

```python
from src.training.checkpointing import (
    save_checkpoint as save_training_checkpoint,
    load_checkpoint as load_training_checkpoint,
)
```

استخدمنا أسماء مختلفة لتجنب التعارض مع وظيفة حفظ Best Checkpoint الموجودة مسبقاً في ملف التدريب.

### 4.2 New CLI Arguments

أضفنا خيارين جديدين:

```powershell
--resume
```

لاستكمال التدريب من Latest Checkpoint.

والخيار:

```powershell
--checkpoint-interval
```

لتحديد عدد خطوات التدريب بين عمليات الحفظ الدورية.

القيمة الافتراضية:

```text
100
```

مثال:

```powershell
python -m src.training.train_gpt --name experiment --max-iters 1000 --checkpoint-interval 100
```

### 4.3 Checkpoint File Paths

أصبح التدريب يستخدم مسارين منفصلين:

```text
checkpoints/
    experiment_best.pt
    experiment_latest.pt
```

يتم تحديث Best Checkpoint عند تحسن Validation Loss.

أما Latest Checkpoint فيتم تحديثه وفقاً لـ Checkpoint Interval، وكذلك عند انتهاء التدريب.

### 4.4 Preserving the Legacy Best Checkpoint

من المهم الحفاظ على توافق المشروع مع الدروس السابقة.

لذلك أبقينا بنية Best Checkpoint القديمة دون تغيير، وتتضمن:

```python
{
    "iteration": ...,
    "model_state_dict": ...,
    "optimizer_state_dict": ...,
    "scheduler_state_dict": ...,
    "validation_loss": ...,
    "config": ...,
    "tokenizer": ...,
}
```

هذا يحافظ على توافق أدوات تحميل النماذج وتوليد النصوص التي تعتمد على هذه الصيغة.

---

## Part 5 — Implementing Resume Training

### 5.1 The Resume Argument

عند تشغيل التدريب باستخدام:

```powershell
--resume
```

يقوم البرنامج بتحميل Latest Checkpoint واستعادة حالة التدريب.

تتم استعادة:

1. Model State.
2. Optimizer State.
3. Scheduler State.
4. Training State.
5. RNG State.
6. Tokenizer and Configuration.

### 5.2 Configuration Validation

قبل استكمال التدريب، يجب التأكد من توافق إعدادات التجربة مع Checkpoint المحفوظ.

على سبيل المثال، لا ينبغي تحميل Checkpoint باستخدام إعدادات مختلفة بصورة غير متوافقة مع النموذج الذي تم تدريبه.

استثنينا `max_iters` من مقارنة الإعدادات؛ لأننا نحتاج إلى السماح بزيادة العدد المستهدف من خطوات التدريب عند الاستكمال.

مثال:

- التدريب الأول: 3 Steps.
- التدريب الثاني: استكمال حتى 5 Steps.

لا نريد اعتبار زيادة `max_iters` اختلافاً يمنع الاستكمال.

### 5.3 Restoring the Training Position

بعد استعادة Training State، يبدأ التدريب من عدد الخطوات المحفوظة:

```python
range(training_steps, max_iters)
```

وهذا يمنع إعادة تنفيذ الخطوات السابقة.

كما يتحقق البرنامج من اتساق:

```python
next_iteration
```

مع:

```python
training_steps
```

ويمنع استكمال التدريب إذا كانت حالة Checkpoint غير متوافقة مع العدد المستهدف أو إذا كان التدريب قد انتهى بسبب Early Stopping.

### 5.4 Saving Latest Checkpoint

يتم حفظ Latest Checkpoint بشكل دوري وفقاً للقيمة المحددة في:

```powershell
--checkpoint-interval
```

ويتم حفظه أيضاً عند انتهاء التدريب.

بهذه الطريقة، إذا توقف البرنامج بصورة غير متوقعة، يمكننا استعادة أحدث حالة تم حفظها، مع العلم أن الخطوات التي حدثت بعد آخر حفظ قد تحتاج إلى إعادة تنفيذها.

---

## Part 6 — Testing Checkpointing

### 6.1 Unit Tests

أضفنا:

```text
tests/test_checkpointing.py
```

وتغطي الاختبارات وظائف Checkpointing الأساسية، ومنها:

- حفظ واستعادة Model.
- حفظ واستعادة Optimizer.
- حفظ واستعادة Scheduler.
- حفظ واستعادة Training State.
- حفظ واستعادة RNG State.
- التعامل مع Random Generators المستقلة.

شغّلنا الاختبارات المركزة:

```powershell
python -m pytest tests/test_checkpointing.py -v
```

النتيجة:

```text
18 passed in 3.64s
```

لم تفشل أي من الاختبارات.

---

## Part 7 — Practical Checkpointing Experiment

### 7.1 Initial Training

بدأنا تجربة عملية باستخدام:

```powershell
python -m src.training.train_gpt --name lesson19_resume_test --max-iters 3 --checkpoint-interval 1
```

الإعدادات المهمة:

| Parameter | Value |
|---|---|
| Experiment | `lesson19_resume_test` |
| Max Iterations | 3 |
| Checkpoint Interval | 1 |
| Language | English |
| Tokenizer | Character |
| Device | CPU |

تم تنفيذ 3 Training Steps بنجاح.

تم إنشاء:

```text
checkpoints/
    lesson19_resume_test_best.pt
    lesson19_resume_test_latest.pt
```

وكانت النتائج النهائية:

| Metric | Result |
|---|---:|
| Training Steps | 3 |
| Final Training Loss | 4.1969 |
| Final Validation Loss | 4.2286 |
| Best Iteration | 3 |
| Input Tokens | 384 |

### 7.2 Resuming Training

بعد انتهاء التدريب الأول، استكملنا التدريب حتى 5 Steps باستخدام:

```powershell
python -m src.training.train_gpt --name lesson19_resume_test --max-iters 5 --checkpoint-interval 1 --resume
```

تم تحميل Latest Checkpoint بنجاح.

بدأ البرنامج من 3 Steps مكتملة، ونفذ الخطوتين المتبقيتين فقط.

النتائج:

| Metric | Result |
|---|---:|
| Previously Completed Steps | 3 |
| Additional Steps | 2 |
| Total Training Steps | 5 |
| Final Training Loss | 4.1557 |
| Final Validation Loss | 4.2139 |
| Best Iteration | 5 |
| Input Tokens | 640 |

تم تحديث Best وLatest Checkpoints بعد استكمال التدريب.

### 7.3 Experiment Conclusion

نجحت التجربة في إثبات أن البرنامج يستطيع:

- حفظ حالة التدريب بعد كل Step عند استخدام `checkpoint-interval 1`.
- استعادة حالة التدريب المحفوظة.
- استكمال التدريب من النقطة السابقة.
- الوصول إلى 5 Steps دون إعادة تنفيذ الخطوات الثلاث السابقة.

هذه التجربة تثبت صحة مسار الحفظ والاستعادة عملياً، لكنها ليست اختباراً لمطابقة النتائج العددية بين تشغيل متصل وتشغيل مقسّم إلى جلستين مستقلتين.

---

## Part 8 — Inspecting Saved Checkpoints

بعد انتهاء التجربة، فحصنا محتويات الملفين باستخدام Python.

### 8.1 Latest Checkpoint

كانت المفاتيح الرئيسية:

```python
[
    "format_version",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "training_state",
    "rng_state",
    "config",
    "tokenizer",
]
```

وكانت النتائج:

| Field | Value |
|---|---:|
| Training Steps | 5 |
| Next Iteration | 5 |
| Best Iteration | 5 |
| Best Validation Loss | 4.213900089263916 |
| Training History Entries | 3 |

عدد Training History Entries لا يلزم أن يساوي عدد Training Steps؛ لأن تسجيل History يعتمد على Evaluation Interval، إضافة إلى التقييم النهائي.

### 8.2 Best Checkpoint

تحققنا من بقاء صيغة Best Checkpoint القديمة.

المفاتيح السبعة الموجودة:

```python
[
    "iteration",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "validation_loss",
    "config",
    "tokenizer",
]
```

وكانت النتائج:

| Field | Value |
|---|---:|
| Best Iteration | 5 |
| Validation Loss | 4.213900089263916 |

هذا يؤكد أن إضافة Latest Checkpoint لم تتطلب تغيير صيغة Best Checkpoint.

---

## Part 9 — Full Test Suite

بعد نجاح Unit Tests والتجربة العملية، شغّلنا مجموعة الاختبارات الكاملة:

```powershell
python -m pytest -v
```

النتيجة النهائية:

```text
157 passed in 111.93s
```

لم تفشل أي من الاختبارات.

كما تحققنا من سلامة صياغة ملف التدريب باستخدام:

```powershell
python -m py_compile src/training/train_gpt.py
```

اكتمل الأمر دون أخطاء.

---

## Part 10 — Files Modified or Added

| File | Purpose |
|---|---|
| `src/training/checkpointing.py` | حفظ واستعادة حالة التدريب الكاملة |
| `src/training/train_gpt.py` | دمج Checkpointing وResume Training في CLI |
| `tests/test_checkpointing.py` | اختبارات الحفظ والاستعادة |
| `checkpoints/lesson19_resume_test_best.pt` | Best Checkpoint للتجربة العملية |
| `checkpoints/lesson19_resume_test_latest.pt` | Latest Checkpoint للتجربة العملية |
| `reports/lesson19_resume_test_history.csv` | سجل التدريب للتجربة |
| `reports/lesson19_resume_test_metrics.csv` | مقاييس التدريب للتجربة |

ملاحظة: ملفات Checkpoints وCSV المذكورة هي نواتج التجربة المحلية، وليست بالضرورة ملفات سيتم إضافتها إلى Git.

---

## Part 11 — Final Conclusions

### 11.1 What Did We Learn?

1. Checkpointing يسمح بحفظ حالة التدريب واستعادتها لاحقاً.
2. Model Weights وحدها لا تكفي لاستكمال التدريب بنفس الحالة.
3. يجب حفظ Optimizer وScheduler States لاستعادة مسار التدريب بصورة صحيحة.
4. حفظ RNG State مهم للحفاظ على قابلية إعادة الإنتاج.
5. Best Checkpoint يحتفظ بأفضل نتيجة، بينما Latest Checkpoint يحتفظ بأحدث حالة تدريب.
6. Resume Training يسمح باستكمال التدريب دون إعادة الخطوات السابقة.
7. Configuration Validation يساعد على منع استعادة Checkpoint بإعدادات غير متوافقة.
8. الحفاظ على صيغة Best Checkpoint القديمة يمنع كسر أدوات التوليد والتقييم السابقة.
9. Unit Tests والتجارب العملية تساعد على التحقق من صحة نظام الحفظ والاستعادة.

### 11.2 Final Result

نجحنا في إضافة نظام Checkpointing متكامل إلى مشروع GPT.

تم اختبار التدريب الأولي، ثم استكمال التدريب من 3 إلى 5 Steps، والتحقق من محتويات Best وLatest Checkpoints.

كما اجتازت مجموعة الاختبارات الكاملة 157 اختباراً دون إخفاق.

---

## Checkpoint — Lesson 19 Completed

- [x] Understanding Checkpointing
- [x] Understanding Best vs Latest Checkpoints
- [x] Saving Model State
- [x] Saving Optimizer State
- [x] Saving Scheduler State
- [x] Saving Training State
- [x] Saving and Restoring RNG State
- [x] Adding Resume CLI Argument
- [x] Adding Checkpoint Interval
- [x] Configuration Validation
- [x] Preserving Legacy Best Checkpoint Format
- [x] Practical Training Experiment
- [x] Resume Training Experiment
- [x] Inspecting Saved Checkpoints
- [x] Unit Tests: 18 Passed
- [x] Full Test Suite: 157 Passed

**Next Step:** Review Lesson 19 documentation, select the exact files for Git, then commit and push the completed lesson.