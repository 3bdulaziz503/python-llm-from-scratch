
# Lesson 10: Training History and Analysis

## 1. Lesson Objectives

In this lesson, we learned how to:

- Understand the difference between Training Loss and Validation Loss.
- Identify Overfitting and Underfitting.
- Record training metrics during model training.
- Visualize training progress using loss curves.
- Compare experiments with different learning rates.
- Understand and implement Early Stopping.
- Save and restore the Best Checkpoint.

---

## 2. Training Loss vs Validation Loss

### Training Loss

Training Loss measures how well the model performs on the training dataset.

It helps us understand whether the model is learning from the training data.

### Validation Loss

Validation Loss measures how well the model performs on data that was not used to update the model's weights.

It helps us estimate the model's ability to generalize to unseen data.

### Why do we need both?

A model may perform well on training data but poorly on validation data.

Therefore, monitoring both metrics gives us a better understanding of the training process.

---

## 3. Overfitting and Underfitting

### Overfitting

Overfitting happens when a model learns the training data too specifically and performs poorly on unseen data.

A possible indicator:

- Training Loss continues decreasing.
- Validation Loss starts increasing consistently.

A single increase in Validation Loss is not enough to conclude that Overfitting has occurred.

We should observe the overall trend across multiple evaluations.

### Underfitting

Underfitting happens when the model has not learned enough patterns from the data.

Possible indicators:

- Training Loss remains high.
- Validation Loss also remains high.

---

## 4. Recording Training History

We added a `training_history` list to record evaluation results.

Each record contains:

- `iteration`
- `train_loss`
- `validation_loss`

Example:

```python
training_history.append({
    "iteration": iteration,
    "train_loss": train_loss,
    "validation_loss": validation_loss
})
```

We also export the results to CSV files.

Example:

```text
reports/
    experiment_01_lr_001.csv
    experiment_02_lr_01.csv
    experiment_03_early_stopping.csv
```

This allows us to analyze and compare experiments after training.

---

## 5. Visualizing Training History

We created:

`experiments/plot_training_history.py`

This script reads the training history CSV file and plots:

- Training Loss.
- Validation Loss.

Generated output:

`reports/training_history.png`

Loss curves help us observe how the model improves over time and whether the training and validation trends differ.

---

## 6. Comparing Experiments

We created:

`experiments/compare_experiments.py`

This script compares two experiments with different learning rates.

### Experiment 01

Learning Rate:

`0.001`

Results:

- Best Validation Loss: `2.5243`
- Best iteration: `1000`
- Final Training Loss: `2.6834`
- Final Validation Loss: `2.5243`

### Experiment 02

Learning Rate:

`0.01`

Results:

- Best Validation Loss: `2.3420`
- Best iteration: `1000`
- Final Training Loss: `2.4901`
- Final Validation Loss: `2.3420`

### Comparison

| Metric | Experiment 01 | Experiment 02 |
|---|---:|---:|
| Learning Rate | 0.001 | 0.01 |
| Best Validation Loss | 2.5243 | 2.3420 |
| Best Iteration | 1000 | 1000 |
| Final Training Loss | 2.6834 | 2.4901 |

Experiment 02 achieved a lower Validation Loss in this particular run.

The improvement was approximately 7.2%.

This does not prove that `0.01` is always a better learning rate.

The result applies to these experiments and their specific configurations.

### Controlled Experiments

To compare learning rates fairly, we kept the other training settings the same and changed only the learning rate.

This helps us understand the effect of the parameter being tested.

However, both experiments used one random seed, so additional runs with different seeds would provide stronger evidence.

---

## 7. Learning Rate Effects

The Learning Rate controls how much the model's parameters change during each optimization step.

A learning rate that is too small may make training slow.

A learning rate that is too large may cause unstable training and fluctuations in the loss.

Our experiments showed:

- `0.001`: slower but relatively smooth learning.
- `0.01`: faster early improvement and a lower final Validation Loss in this run.
- `0.1`: unstable behavior and triggered Early Stopping.

The best learning rate depends on the model, dataset, and training configuration.

---

## 8. Early Stopping

Early Stopping is a technique that stops training when Validation Loss does not improve for a specified number of consecutive evaluations.

### Patience

We used:

```python
patience = 3
```

This means that training stops after three consecutive evaluations without improvement in Validation Loss.

### How it works

1. If Validation Loss improves, save a new Best Checkpoint.
2. Reset the patience counter to zero.
3. If Validation Loss does not improve, increase the counter.
4. Stop training when the counter reaches the patience value.

Early Stopping helps avoid continuing training when validation performance is no longer improving.

It does not identify the exact reason why Validation Loss stopped improving.

---

## 9. Experiment 03: Early Stopping

We ran:

```powershell
python -m src.training.train_gpt --name experiment_03_early_stopping --learning-rate 0.1
```

Configuration:

| Parameter | Value |
|---|---:|
| Learning Rate | 0.1 |
| Batch Size | 16 |
| Block Size | 8 |
| Maximum Iterations | 1000 |
| Evaluation Interval | 100 |
| Patience | 3 |

### Results

| Iteration | Validation Loss | Result |
|---:|---:|---|
| 0 | 4.3335 | New Best |
| 100 | 3.2063 | New Best |
| 200 | 3.0163 | New Best |
| 300 | 3.0486 | No Improvement |
| 400 | 3.0713 | No Improvement |
| 500 | 2.9831 | New Best |
| 600 | 3.1203 | No Improvement |
| 700 | 3.1569 | No Improvement |
| 800 | 3.1772 | Early Stopping |

### Analysis

At iteration 500, the model achieved its best Validation Loss:

`2.9831`

After that, Validation Loss did not improve for three consecutive evaluations.

Therefore, Early Stopping was triggered at iteration 800.

The model stopped before reaching the maximum of 1000 iterations.

The increasing Training Loss and Validation Loss in the later evaluations suggest unstable training in this experiment.

However, these results alone do not prove that Overfitting occurred.

---

## 10. Best Checkpoint vs Latest Model State

These two concepts are important.

### Best Checkpoint

The Best Checkpoint contains the model parameters from the iteration that achieved the lowest Validation Loss.

In Experiment 03:

- Best iteration: `500`
- Best Validation Loss: `2.9831`

### Latest Model State

The latest model state represents the model at the point where training stopped.

In Experiment 03:

- Stopping iteration: `800`
- Validation Loss: `3.1772`

### Which one should we use?

If we want the model with the best validation performance, we should load the Best Checkpoint from iteration 500.

The latest model state is not necessarily the best model.

---

## 11. Important Notes and Limitations

- Training Loss and Validation Loss provide different but complementary information.
- A single increase in Validation Loss does not prove Overfitting.
- `eval_interval` determines how frequently evaluation occurs.
- `eval_iters` determines how many batches are used to estimate loss.
- Since we used `eval_iters = 10`, loss estimates may fluctuate.
- Our learning-rate comparison used one random seed.
- We cannot conclude that one learning rate is universally better from only these experiments.
- Early Stopping detects a lack of validation improvement; it does not diagnose its cause.
- Best Checkpoint and Early Stopping serve different but complementary purposes.

---

## 12. Files Created or Updated

### Updated

- `src/training/train_gpt.py`

### Created

- `experiments/plot_training_history.py`
- `experiments/compare_experiments.py`
- `reports/training_history.png`
- `reports/experiment_comparison.png`
- `reports/experiment_01_lr_001.csv`
- `reports/experiment_02_lr_01.csv`
- `reports/experiment_03_early_stopping.csv`

### Checkpoints

- `checkpoints/experiment_01_lr_001_best.pt`
- `checkpoints/experiment_02_lr_01_best.pt`
- `checkpoints/experiment_03_early_stopping_best.pt`

---

## 13. Lesson Summary

In this lesson, we learned how to monitor and analyze GPT training rather than focusing only on the final loss.

We implemented training history recording, visualized loss curves, compared learning rates, and added Early Stopping.

Most importantly, we learned that the latest model is not always the best model.

The Best Checkpoint allows us to preserve the model that achieved the best Validation Loss.

**Lesson 10 Completed: Training History and Analysis.**