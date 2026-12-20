# Lesson 17 — Training Optimization

## Overview

This lesson introduces three techniques used to improve and stabilize neural network training:

1. Weight Decay
2. Gradient Clipping
3. Gradient Norm Monitoring

The techniques were integrated into the existing GPT training pipeline and evaluated through controlled experiments using the English character-level dataset.

The lesson also adds reusable optimization utilities and automated tests.

---

## 1. Weight Decay

### Concept

Weight Decay is a regularization technique that discourages model parameters from growing excessively.

With AdamW, weight decay is applied directly to model parameters during the optimizer update.

The optimizer is configured as follows:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.learning_rate,
    weight_decay=args.weight_decay,
)
```

### Implementation

A new command-line argument was introduced:

```powershell
--weight-decay
```

Default value:

```text
0.01
```

The implementation currently applies weight decay to all model parameters, including Bias and LayerNorm parameters. This is a simplified policy for this lesson.

The argument is validated to ensure that its value is finite and non-negative.

### Experiments

Three experiments were conducted using:

- Dataset: English
- Tokenizer: Character
- Training iterations: 1000
- Learning rate: 0.001
- Batch size: 16
- Block size: 8
- Scheduler: Disabled
- Gradient clipping: Disabled
- Random seed: 42

| Experiment | Weight Decay | Final Validation Loss |
|---|---:|---:|
| WD 0 | 0.0 | 2.511992 |
| WD 0.001 | 0.001 | 2.512100 |
| WD 0.01 | 0.01 | 2.513064 |

### Observations

The experiment with Weight Decay disabled achieved the lowest validation loss.

However, the differences were small.

These results do not establish that Weight Decay is generally harmful. They only describe its effect under the specific configuration tested in this experiment.

Additional experiments with different seeds, model configurations, and datasets would be necessary for stronger conclusions.

---

## 2. Gradient Norm

### Concept

During backpropagation, each model parameter receives a gradient.

The global L2 gradient norm measures the overall magnitude of all available gradients:

\[
\|\nabla\theta\|_2 =
\sqrt{\sum_i \|g_i\|_2^2}
\]

Where:

- \(\theta\) represents model parameters.
- \(g_i\) represents the gradient of parameter \(i\).

Monitoring gradient norms helps identify unusually large gradients and provides insight into training behavior.

### Implementation

A new module was created:

```text
src/training/training_optimization.py
```

It includes:

```python
calculate_gradient_norm(parameters)
```

The function:

- Calculates the global L2 norm.
- Supports parameter iterables and generators.
- Ignores parameters without gradients.
- Returns zero when no gradients are available.
- Rejects non-finite gradient norms.
- Does not modify the original gradients.

### Training Metrics

The training pipeline records:

- Mean gradient norm
- Maximum gradient norm

The norm is measured after backpropagation and before gradient clipping.

This distinction is important when interpreting the recorded values.

---

## 3. Gradient Clipping

### Concept

Gradient Clipping limits the global gradient norm to a specified maximum value.

The scaling factor can be expressed as:

\[
\text{scale} =
\min\left(1,\frac{\text{max\_norm}}{\|\nabla\theta\|_2}\right)
\]

The gradients are then scaled by this factor.

If the original norm is below the threshold, the gradients remain unchanged.

### Implementation

The optimization module includes:

```python
clip_gradients(parameters, max_norm=1.0)
```

It uses PyTorch's built-in implementation:

```python
torch.nn.utils.clip_grad_norm_(
    parameters,
    max_norm,
    error_if_nonfinite=True,
)
```

The function returns the original gradient norm before clipping.

The training pipeline provides two command-line arguments:

```powershell
--enable-gradient-clipping
--max-grad-norm
```

The default maximum norm is:

```text
1.0
```

Gradient clipping is disabled unless explicitly enabled.

---

## 4. Gradient Clipping Experiments

Three configurations were compared.

The reference experiment used Weight Decay 0.01 without gradient clipping.

| Configuration | Gradient Clipping | Max Norm | Final Validation Loss |
|---|---|---:|---:|
| No clipping | Disabled | — | 2.513064 |
| Clipping 1.0 | Enabled | 1.0 | 2.5131 |
| Clipping 0.5 | Enabled | 0.5 | 2.5215 |

All experiments used 1000 training iterations.

### Gradient Norm Observations

| Configuration | Mean Gradient Norm | Maximum Gradient Norm |
|---|---:|---:|
| No clipping | 0.617298 | 1.025160 |
| Clipping 1.0 | 0.617295 | 1.025160 |
| Clipping 0.5 | 0.620189 | 1.066355 |

The recorded maximum norm can exceed the clipping threshold because the training pipeline records the norm before clipping.

### Observations

- Clipping at 1.0 produced a validation result very close to the experiment without clipping.
- Clipping at 0.5 produced a slightly higher validation loss.
- A lower clipping threshold is not necessarily better.
- The results do not establish a universally optimal clipping threshold.

The experiments were conducted with one random seed and one model configuration. Repeated runs would be needed to evaluate whether these small differences are consistent.

---

## 5. Integration into the Training Pipeline

The following capabilities were added to:

```text
src/training/train_gpt.py
```

### New command-line arguments

| Argument | Purpose | Default |
|---|---|---:|
| `--weight-decay` | AdamW weight decay | 0.01 |
| `--enable-gradient-clipping` | Enable gradient clipping | Disabled |
| `--max-grad-norm` | Maximum gradient norm | 1.0 |

### Training sequence

The relevant optimization sequence is:

1. Calculate model predictions.
2. Calculate training loss.
3. Clear previous gradients.
4. Perform backpropagation.
5. Calculate gradient norm.
6. Optionally clip gradients.
7. Update model parameters.
8. Record optimization metrics.

The implementation also validates optimization arguments and stores relevant configuration values in the training checkpoint.

---

## 6. Example Commands

### Train without gradient clipping

```powershell
python -m src.training.train_gpt `
    --name lesson17_example `
    --max-iters 1000 `
    --disable-scheduler `
    --weight-decay 0.01
```

### Train with gradient clipping

```powershell
python -m src.training.train_gpt `
    --name lesson17_clipping_example `
    --max-iters 1000 `
    --disable-scheduler `
    --enable-gradient-clipping `
    --max-grad-norm 1.0 `
    --weight-decay 0.01
```

### Experiment with a stricter clipping threshold

```powershell
python -m src.training.train_gpt `
    --name lesson17_clipping_05_example `
    --max-iters 1000 `
    --disable-scheduler `
    --enable-gradient-clipping `
    --max-grad-norm 0.5 `
    --weight-decay 0.01
```

---

## 7. Automated Tests

A new test module was added:

```text
tests/test_training_optimization.py
```

It contains 28 tests covering:

- Global gradient norm calculation.
- Multiple parameters.
- Parameters without gradients.
- Empty parameter collections.
- Generator inputs.
- Preservation of original gradients.
- Non-finite gradients.
- Invalid parameter inputs.
- Gradient clipping.
- Gradients below the clipping threshold.
- Invalid clipping thresholds.
- Non-finite clipping values.

### Full Test Suite

The complete project test suite was executed:

```powershell
python -m pytest -v
```

Result:

```text
136 passed in 111.13s
```

All tests passed.

The following command was also executed:

```powershell
git diff --check
```

No whitespace errors were reported.

---

## 8. Experiment Reports

The following experiment reports were selected for the lesson:

### Weight Decay

```text
reports/lesson17_wd_0_history.csv
reports/lesson17_wd_0_metrics.csv

reports/lesson17_wd_001_history.csv
reports/lesson17_wd_001_metrics.csv

reports/lesson17_wd_01_history.csv
reports/lesson17_wd_01_metrics.csv
```

### Gradient Clipping

```text
reports/lesson17_clipping_1000_history.csv
reports/lesson17_clipping_1000_metrics.csv

reports/lesson17_clipping_05_1000_history.csv
reports/lesson17_clipping_05_1000_metrics.csv
```

Short smoke tests and unrelated validation reports are not included in this selected experiment set.

---

## 9. Key Takeaways

After completing this lesson:

- Weight Decay can act as a regularization technique.
- Gradient Norm provides a way to monitor gradient magnitude.
- Gradient Clipping can limit excessively large gradients.
- The clipping threshold affects training behavior.
- Optimization techniques should be evaluated experimentally rather than assumed to improve results.
- Validation loss, training behavior, and reproducibility should all be considered when comparing experiments.

### Final Status

- [x] Weight Decay integrated.
- [x] Gradient Norm implemented.
- [x] Gradient Clipping implemented.
- [x] Optimization metrics integrated.
- [x] Command-line arguments validated.
- [x] Experiment comparisons completed.
- [x] Automated tests added.
- [x] Full test suite passed: 136 tests.

**Lesson 17 — Training Optimization is ready for Git review and completion.**