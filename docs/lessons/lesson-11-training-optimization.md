# Lesson 11: Training Optimization

## 1. Lesson Objectives

In this lesson, we learned how to:

- Understand why a Learning Rate Scheduler is used.
- Understand the behavior of `CosineAnnealingLR`.
- Explain the meaning of `T_max` and `eta_min`.
- Observe how the learning rate changes during training.
- Compare a fixed Learning Rate with a scheduled Learning Rate.
- Run controlled experiments using different `T_max` values.
- Analyze the results using Validation Loss.
- Select the Best Checkpoint based on validation performance.

---

## 2. Learning Rate Scheduler

The Learning Rate controls the size of the updates made to the model parameters during optimization.

In our previous experiments, we used a fixed Learning Rate. This means the Optimizer used the same Learning Rate throughout training.

A Learning Rate Scheduler changes the Learning Rate according to a predefined schedule.

A scheduler does not directly update the model parameters. The Optimizer still performs the parameter updates; the scheduler changes the Learning Rate used by the Optimizer.

### Why use a scheduler?

A changing Learning Rate can help control the training process.

For example:

- A larger Learning Rate can allow larger updates.
- A smaller Learning Rate can allow finer updates.
- A schedule determines how the Learning Rate changes over time.

A scheduler is not guaranteed to improve every training run. Its effect must be evaluated experimentally.

---

## 3. CosineAnnealingLR

We used PyTorch's `CosineAnnealingLR` scheduler.

It changes the Learning Rate according to a cosine-shaped schedule, moving from the initial Learning Rate toward a minimum Learning Rate.

The main parameters in our experiments were:

| Parameter | Meaning |
|---|---|
| `T_max` | The number of scheduler steps used to reach the minimum Learning Rate in the first cosine descent. |
| `eta_min` | The minimum Learning Rate reached by the schedule. |

Our configured values were:

```python
learning_rate = 0.001
eta_min = 0.0001
```

The scheduler was configured using:

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=scheduler_t_max,
    eta_min=eta_min
)
```

The scheduler was stepped after the Optimizer update:

```python
optimizer.step()

if scheduler is not None:
    scheduler.step()
```

### Understanding T_max

`T_max` controls how quickly the Learning Rate descends toward `eta_min`.

- A smaller `T_max` makes the first descent faster.
- A larger `T_max` makes the first descent slower.
- When the first descent reaches `eta_min`, the behavior after that depends on whether training continues beyond `T_max`.

In our experiments, training continued beyond `T_max` for some configurations. With `CosineAnnealingLR`, the Learning Rate then follows the cosine schedule upward again; this is not the same as configuring a separate restart scheduler.

---

## 4. Baseline: Fixed Learning Rate

Before comparing scheduler configurations, we need a baseline.

A Baseline experiment uses a fixed Learning Rate and does not use a scheduler.

Our Baseline configuration used:

| Parameter | Value |
|---|---:|
| Learning Rate | 0.001 |
| Scheduler | Disabled |
| Maximum Iterations | 3000 |

Command:

```powershell
python -m src.training.train_gpt --name experiment_08_baseline_3000 --disable-scheduler
```

The Baseline provides a reference result. We can compare scheduled experiments against it to evaluate whether the scheduler improved validation performance.

---

## 5. Preliminary Cosine Scheduler Experiments

Before running the longer comparison, we tested several `T_max` values for 1000 iterations.

### Results

| Experiment | T_max | Validation Loss at Iteration 1000 |
|---|---:|---:|
| Experiment 04 | 1000 | 2.7115 |
| Experiment 05 | 2000 | 2.5605 |
| Experiment 06 | 3000 | 2.5384 |
| Experiment 07 | 10000 | 2.5246 |

The Learning Rate at iteration 1000 illustrates how differently the schedules progressed:

| Experiment | T_max | Learning Rate at Iteration 1000 |
|---|---:|---:|
| Experiment 04 | 1000 | 0.000100 |
| Experiment 05 | 2000 | 0.000550 |
| Experiment 06 | 3000 | 0.000775 |
| Experiment 07 | 10000 | 0.000978 |

### Analysis

The larger `T_max` values produced a slower decrease in the Learning Rate during this 1000-iteration period.

Experiment 07, with `T_max = 10000`, had the lowest Validation Loss among these four preliminary scheduler experiments at iteration 1000.

However, these experiments ran for only 1000 iterations. They should not be treated as a direct final comparison with the 3000-iteration experiments in the next section.

These preliminary results helped us choose scheduler configurations for further testing.

---

## 6. Controlled Comparison: 3000 Iterations

We then performed a longer comparison.

The experiments used the same model and training configuration, and each ran for 3000 iterations. We changed the scheduler strategy or the `T_max` value.

### Experiment Configurations

| Experiment | Scheduler | T_max | Maximum Iterations |
|---|---|---:|---:|
| Experiment 08: Baseline | Disabled | — | 3000 |
| Experiment 09 | CosineAnnealingLR | 1000 | 3000 |
| Experiment 10 | CosineAnnealingLR | 2000 | 3000 |
| Experiment 11 | CosineAnnealingLR | 3000 | 3000 |

Commands:

```powershell
python -m src.training.train_gpt --name experiment_08_baseline_3000 --disable-scheduler

python -m src.training.train_gpt --name experiment_09_cosine_1000 --scheduler-t-max 1000

python -m src.training.train_gpt --name experiment_10_cosine_2000 --scheduler-t-max 2000

python -m src.training.train_gpt --name experiment_11_cosine_3000 --scheduler-t-max 3000
```

### Best Validation Results

| Experiment | Scheduler | T_max | Best Validation Loss | Best Iteration |
|---|---|---:|---:|---:|
| Baseline | Disabled | — | **2.3881** | 3000 |
| Experiment 09 | Cosine | 1000 | 2.4534 | 3000 |
| Experiment 10 | Cosine | 2000 | 2.4899 | 2100 |
| Experiment 11 | Cosine | 3000 | 2.4350 | 2100 |

The Baseline achieved the lowest Best Validation Loss in this group of experiments.

### Final Results

| Experiment | Final Training Loss | Final Validation Loss |
|---|---:|---:|
| Baseline | 2.4127 | 2.3881 |
| Cosine, T_max = 1000 | 2.4872 | 2.4534 |
| Cosine, T_max = 2000 | 2.5258 | 2.4913 |
| Cosine, T_max = 3000 | 2.4833 | 2.4501 |

The final result and the best result are not always the same. For example, Experiment 10 and Experiment 11 achieved their best Validation Loss before the final iteration.

This is why we should evaluate and preserve the Best Checkpoint rather than automatically assuming that the final model state is the best one.

---

## 7. Learning Rate Behavior During the 3000-Iteration Experiments

The Learning Rate values recorded in the CSV files show how each schedule behaved.

### Baseline

The scheduler was disabled, so the Learning Rate remained fixed at `0.001` throughout training.

### Cosine, T_max = 1000

| Iteration | Learning Rate |
|---:|---:|
| 0 | 0.001000 |
| 500 | 0.000550 |
| 1000 | 0.000100 |
| 1500 | 0.000550 |
| 2000 | 0.001000 |
| 2500 | 0.000550 |
| 3000 | 0.000100 |

Because training continued beyond `T_max`, the Learning Rate increased again after reaching its minimum, then decreased as the cosine schedule continued.

### Cosine, T_max = 2000

| Iteration | Learning Rate |
|---:|---:|
| 0 | 0.001000 |
| 1000 | 0.000550 |
| 2000 | 0.000100 |
| 3000 | 0.000550 |

The Learning Rate reached its minimum at iteration 2000 and then increased during the remaining training.

### Cosine, T_max = 3000

| Iteration | Learning Rate |
|---:|---:|
| 0 | 0.001000 |
| 1000 | 0.000775 |
| 2000 | 0.000325 |
| 3000 | 0.000100 |

The Learning Rate decreased throughout the 3000-iteration training period and reached `eta_min` at the end.

---

## 8. Analysis and Interpretation

Our results showed that:

- The fixed Learning Rate Baseline achieved the best Validation Loss in the 3000-iteration comparison.
- Cosine with `T_max = 3000` was the best of the three scheduled experiments.
- Cosine with `T_max = 2000` had the highest Best Validation Loss among the four main experiments.
- A scheduler does not automatically produce better validation performance.
- The value of `T_max` changes the Learning Rate trajectory and can affect the optimization process.
- The Best Checkpoint may occur before the final iteration.

The difference between the Baseline and Cosine with `T_max = 3000` was:

```text
2.4349847 - 2.3881030 = 0.0468817
```

The Baseline's Best Validation Loss was lower by approximately `0.0469`.

### Main Conclusion

For this model, dataset, training configuration, and set of experiments, the fixed Learning Rate of `0.001` performed better than the tested CosineAnnealingLR configurations.

This conclusion is limited to the experiments we ran. It does not mean that Learning Rate Schedulers are generally ineffective.

Additional runs with different random seeds and other configurations would provide stronger evidence.

---

## 9. Separate Experiments: Weight Decay

We also have two CSV files from separate Weight Decay experiments:

- `reports/lesson11_weight_decay_00.csv`
- `reports/lesson11_weight_decay_01.csv`

Their Validation Loss values at iteration 1000 were:

| File | Validation Loss at Iteration 1000 |
|---|---:|
| `lesson11_weight_decay_00.csv` | 2.5234 |
| `lesson11_weight_decay_01.csv` | 2.5339 |

The first file had a slightly lower Validation Loss in this run.

These results are recorded separately from the main scheduler comparison because Weight Decay is a different training setting. The CSV output alone does not establish the complete experiment configuration, so these results should not be used to draw a detailed conclusion about Weight Decay without checking the corresponding run settings.

A separate experiment should investigate Weight Decay systematically.

---

## 10. Important Notes and Limitations

- Validation Loss is used to compare validation performance; a lower value is better for this metric.
- A lower Validation Loss does not, by itself, guarantee better generated text in every situation.
- The preliminary experiments 04–07 ran for 1000 iterations, while experiments 08–11 ran for 3000 iterations. Their results should not be treated as an equal-duration comparison.
- The main comparison kept the training setup consistent while changing the scheduler strategy or `T_max`.
- The experiments used one random seed. Repeating experiments with different seeds would help measure variability.
- `T_max` controls the first cosine descent; training beyond it can produce an upward part of the cosine schedule.
- The Best Checkpoint is selected using Validation Loss and may differ from the final model state.
- Weight Decay experiments are separate from the main Learning Rate Scheduler comparison.

---

## 11. Files and Experiment Records

### Updated

- `src/training/train_gpt.py`

### Experiment CSV Files

Preliminary scheduler experiments:

- `reports/experiment_04_cosine_scheduler.csv`
- `reports/experiment_05_cosine_tmax_2000.csv`
- `reports/experiment_06_cosine_tmax_3000.csv`
- `reports/experiment_07_cosine_tmax_10000.csv`

Main 3000-iteration comparison:

- `reports/experiment_08_baseline_3000.csv`
- `reports/experiment_09_cosine_1000.csv`
- `reports/experiment_10_cosine_2000.csv`
- `reports/experiment_11_cosine_3000.csv`

Separate Weight Decay records:

- `reports/lesson11_weight_decay_00.csv`
- `reports/lesson11_weight_decay_01.csv`

Checkpoint files are stored in `checkpoints/`. This directory is ignored by Git in the current project configuration.

---

## 12. Lesson Summary

In this lesson, we studied how a Learning Rate Scheduler changes the Learning Rate during training.

We explored `CosineAnnealingLR`, learned how `T_max` and `eta_min` affect the schedule, and compared several scheduler configurations with a fixed Learning Rate Baseline.

The fixed Learning Rate of `0.001` achieved the best Validation Loss in our main 3000-iteration comparison.

Most importantly, we learned that optimization strategies must be evaluated through controlled experiments. A more sophisticated training strategy is not necessarily a better strategy for every model and dataset.

**Lesson 11 Completed: Training Optimization.**