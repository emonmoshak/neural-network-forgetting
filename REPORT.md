# Catastrophic Forgetting Experiment Report

**Generated on:** 2025-11-10 11:06:21

---

## Executive Summary

This report presents the results of experiments demonstrating **catastrophic forgetting** in neural networks and the effectiveness of **rehearsal** as a mitigation strategy. The experiments were conducted using the MNIST dataset with a simple feedforward neural network.

### Key Findings

- ✅ **Catastrophic forgetting was successfully demonstrated** with a 99.16% accuracy drop on Task A after learning Task B
- ✅ **Rehearsal strategy effectively mitigated forgetting** by 94.38 percentage points
- ✅ The model maintained 98.31% accuracy on the new task (Task B) in both scenarios

---

## Experiment Design

### Tasks

- **Task A:** Classification of MNIST digits 0-4
- **Task B:** Classification of MNIST digits 5-9

### Model Architecture

- **Type:** Simple Feedforward Neural Network
- **Architecture:** 784 (input) → 128 → 64 → 10 (output)
- **Activation:** ReLU
- **Loss Function:** Cross-Entropy Loss
- **Optimizer:** Adam (learning rate: 0.001)
- **Training Epochs:** 5 per task

### Experimental Scenarios

1. **Baseline:** Train on Task A only
2. **Catastrophic Forgetting:** Train on Task A, then Task B (sequential learning)
3. **Rehearsal Mitigation:** Train on Task A, then Task B with 20% Task A rehearsal

---

## Results

### 1. Task A Performance (Initial Training)

The model was first trained on Task A (digits 0-4):

- **Test Accuracy:** 99.20%
- **Test Loss:** 0.0216

This establishes the baseline performance on the original task.

### 2. Catastrophic Forgetting Demonstration

After training on Task B without any mitigation:

| Metric | Value |
|--------|-------|
| Task A Accuracy (Before Task B) | 99.20% |
| Task A Accuracy (After Task B) | 0.04% |
| **Forgetting (Accuracy Drop)** | **99.16%** |
| Task B Accuracy (New Task) | 98.31% |

**Analysis:** The model experienced significant forgetting of Task A knowledge when learning Task B. This demonstrates the catastrophic forgetting phenomenon where neural networks tend to overwrite previously learned information when trained on new data.

### 3. Rehearsal Mitigation Results

Training on Task B with rehearsal (mixing 20% Task A samples):

| Metric | Value |
|--------|-------|
| Task A Accuracy (Before Task B) | 99.20% |
| Task A Accuracy (After Task B) | 94.42% |
| **Forgetting (Accuracy Drop)** | **4.79%** |
| Task B Accuracy (New Task) | 97.92% |

**Analysis:** By incorporating Task A samples during Task B training, the model retained significantly more knowledge of Task A. The forgetting was reduced by 94.38 percentage points compared to the no-rehearsal scenario.

### 4. Comparison Summary

| Scenario | Task A Accuracy After Task B | Forgetting | Task B Accuracy |
|----------|------------------------------|------------|-----------------|
| Without Rehearsal | 0.04% | 99.16% | 98.31% |
| With Rehearsal | 94.42% | 4.79% | 97.92% |
| **Improvement** | **+94.38%** | **-94.38%** | **-0.39%** |

---

## Visualizations

### Accuracy Comparison

![Accuracy Plot](accuracy_plot.png)

The bar chart shows the model's accuracy across different scenarios:
- Green: Initial Task A performance (baseline)
- Red: Task A performance after Task B training without rehearsal (catastrophic forgetting)
- Blue: Task A performance after Task B training with rehearsal (mitigated forgetting)
- Orange: Task B performance (new task)

### Forgetting Mitigation

![Forgetting Comparison](loss_plot.png)

This chart illustrates the effectiveness of rehearsal in reducing catastrophic forgetting. The rehearsal strategy reduced forgetting by 94.38 percentage points.

---

## Conclusions

### Key Takeaways

1. **Catastrophic Forgetting is Real:** Sequential learning without mitigation leads to significant performance degradation on previously learned tasks (99.16% accuracy drop).

2. **Rehearsal is Effective:** Mixing old data with new data during training (rehearsal) significantly reduces forgetting while maintaining good performance on the new task.

3. **Trade-offs:** The rehearsal strategy requires storing and replaying old data, which has memory and computational costs. However, the benefits in terms of knowledge retention are substantial.

### Practical Implications

- **Continual Learning Systems:** Applications that need to learn new tasks over time should implement forgetting mitigation strategies.
- **Memory Requirements:** Rehearsal requires storing representative samples from previous tasks.
- **Performance Balance:** The rehearsal ratio can be tuned to balance between old task retention and new task learning.

### Future Directions

- Experiment with different rehearsal ratios to find optimal balance
- Explore other mitigation strategies (e.g., elastic weight consolidation, progressive neural networks)
- Test on more complex datasets and architectures
- Investigate selective rehearsal (storing only the most informative samples)

---

## Reproducibility

All experiments were conducted with:
- **Random Seed:** 42 (for reproducibility)
- **Device:** CPU (for accessibility)
- **Framework:** PyTorch 2.9.0+cpu

To reproduce these results:
```bash
python train_task_a.py
python train_task_b.py
python train_with_rehearsal.py
python generate_report.py
```

---

## References

- **Dataset:** MNIST (LeCun et al., 1998)
- **Catastrophic Forgetting:** McCloskey & Cohen (1989)
- **Rehearsal Strategy:** Robins (1995)

---

*This report was automatically generated from experimental data.*
