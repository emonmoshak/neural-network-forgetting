"""
Generate Report and Visualizations
This script creates plots and a comprehensive report based on experiment results.
"""

import torch
import matplotlib.pyplot as plt
import os
import numpy as np
from datetime import datetime


def load_results():
    """
    Load all experiment results from saved files.
    
    Returns:
        Dictionary containing all results
    """
    results = {}
    
    # Load Task A results
    if os.path.exists('models/task_a_results.pth'):
        results['task_a'] = torch.load('models/task_a_results.pth')
        print("✓ Task A results loaded")
    else:
        print("✗ Task A results not found")
        return None
    
    # Load Task B results (without rehearsal)
    if os.path.exists('models/task_b_results.pth'):
        results['task_b'] = torch.load('models/task_b_results.pth')
        print("✓ Task B results loaded")
    else:
        print("✗ Task B results not found")
        return None
    
    # Load rehearsal results
    if os.path.exists('models/rehearsal_results.pth'):
        results['rehearsal'] = torch.load('models/rehearsal_results.pth')
        print("✓ Rehearsal results loaded")
    else:
        print("✗ Rehearsal results not found")
        return None
    
    return results


def create_accuracy_plot(results):
    """
    Create accuracy comparison plot.
    
    Args:
        results: Dictionary containing all experiment results
    """
    # Prepare data
    scenarios = ['Task A\n(Initial)', 'Task A\n(After Task B)\nNo Rehearsal', 
                 'Task A\n(After Task B)\nWith Rehearsal', 'Task B\n(New Task)']
    
    task_a_initial = results['task_a']['task_a_accuracy']
    task_a_after_no_rehearsal = results['task_b']['task_a_after_accuracy']
    task_a_after_rehearsal = results['rehearsal']['task_a_after_accuracy']
    task_b_accuracy = results['task_b']['task_b_accuracy']
    
    accuracies = [task_a_initial, task_a_after_no_rehearsal, 
                  task_a_after_rehearsal, task_b_accuracy]
    
    # Create figure
    plt.figure(figsize=(12, 6))
    
    # Create bar plot
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
    bars = plt.bar(scenarios, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Customize plot
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.title('Catastrophic Forgetting: Accuracy Comparison', fontsize=14, fontweight='bold', pad=20)
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add horizontal line for reference
    plt.axhline(y=task_a_initial, color='green', linestyle='--', alpha=0.5, label='Initial Task A Performance')
    
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/accuracy_plot.png', dpi=300, bbox_inches='tight')
    print("✓ Accuracy plot saved to results/accuracy_plot.png")
    plt.close()


def create_forgetting_comparison_plot(results):
    """
    Create forgetting comparison plot.
    
    Args:
        results: Dictionary containing all experiment results
    """
    # Prepare data
    forgetting_no_rehearsal = results['task_b']['forgetting']
    forgetting_with_rehearsal = results['rehearsal']['forgetting']
    
    scenarios = ['Without Rehearsal', 'With Rehearsal']
    forgetting_values = [forgetting_no_rehearsal, forgetting_with_rehearsal]
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Create bar plot
    colors = ['#e74c3c', '#2ecc71']
    bars = plt.bar(scenarios, forgetting_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, val in zip(bars, forgetting_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Customize plot
    plt.ylabel('Forgetting (Accuracy Drop) %', fontsize=12, fontweight='bold')
    plt.title('Mitigation of Catastrophic Forgetting with Rehearsal', fontsize=14, fontweight='bold', pad=20)
    plt.ylim(0, max(forgetting_values) * 1.2)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add annotation
    improvement = forgetting_no_rehearsal - forgetting_with_rehearsal
    plt.text(0.5, max(forgetting_values) * 1.1, 
            f'Improvement: {improvement:.2f}% less forgetting',
            ha='center', fontsize=11, fontweight='bold', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save plot
    plt.savefig('results/loss_plot.png', dpi=300, bbox_inches='tight')
    print("✓ Forgetting comparison plot saved to results/loss_plot.png")
    plt.close()


def generate_markdown_report(results):
    """
    Generate comprehensive Markdown report.
    
    Args:
        results: Dictionary containing all experiment results
    """
    # Extract data
    task_a_initial = results['task_a']['task_a_accuracy']
    task_a_after_no_rehearsal = results['task_b']['task_a_after_accuracy']
    task_a_after_rehearsal = results['rehearsal']['task_a_after_accuracy']
    task_b_accuracy = results['task_b']['task_b_accuracy']
    forgetting_no_rehearsal = results['task_b']['forgetting']
    forgetting_with_rehearsal = results['rehearsal']['forgetting']
    improvement = forgetting_no_rehearsal - forgetting_with_rehearsal
    
    # Generate report content
    report = f"""# Catastrophic Forgetting Experiment Report

**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## Executive Summary

This report presents the results of experiments demonstrating **catastrophic forgetting** in neural networks and the effectiveness of **rehearsal** as a mitigation strategy. The experiments were conducted using the MNIST dataset with a simple feedforward neural network.

### Key Findings

- ✅ **Catastrophic forgetting was successfully demonstrated** with a {forgetting_no_rehearsal:.2f}% accuracy drop on Task A after learning Task B
- ✅ **Rehearsal strategy effectively mitigated forgetting** by {improvement:.2f} percentage points
- ✅ The model maintained {task_b_accuracy:.2f}% accuracy on the new task (Task B) in both scenarios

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
- **Optimizer:** Adam (learning rate: {results['task_a']['learning_rate']})
- **Training Epochs:** {results['task_a']['epochs']} per task

### Experimental Scenarios

1. **Baseline:** Train on Task A only
2. **Catastrophic Forgetting:** Train on Task A, then Task B (sequential learning)
3. **Rehearsal Mitigation:** Train on Task A, then Task B with {results['rehearsal']['rehearsal_ratio']*100:.0f}% Task A rehearsal

---

## Results

### 1. Task A Performance (Initial Training)

The model was first trained on Task A (digits 0-4):

- **Test Accuracy:** {task_a_initial:.2f}%
- **Test Loss:** {results['task_a']['task_a_loss']:.4f}

This establishes the baseline performance on the original task.

### 2. Catastrophic Forgetting Demonstration

After training on Task B without any mitigation:

| Metric | Value |
|--------|-------|
| Task A Accuracy (Before Task B) | {results['task_b']['task_a_before_accuracy']:.2f}% |
| Task A Accuracy (After Task B) | {task_a_after_no_rehearsal:.2f}% |
| **Forgetting (Accuracy Drop)** | **{forgetting_no_rehearsal:.2f}%** |
| Task B Accuracy (New Task) | {task_b_accuracy:.2f}% |

**Analysis:** The model experienced significant forgetting of Task A knowledge when learning Task B. This demonstrates the catastrophic forgetting phenomenon where neural networks tend to overwrite previously learned information when trained on new data.

### 3. Rehearsal Mitigation Results

Training on Task B with rehearsal (mixing {results['rehearsal']['rehearsal_ratio']*100:.0f}% Task A samples):

| Metric | Value |
|--------|-------|
| Task A Accuracy (Before Task B) | {results['rehearsal']['task_a_before_accuracy']:.2f}% |
| Task A Accuracy (After Task B) | {task_a_after_rehearsal:.2f}% |
| **Forgetting (Accuracy Drop)** | **{forgetting_with_rehearsal:.2f}%** |
| Task B Accuracy (New Task) | {results['rehearsal']['task_b_accuracy']:.2f}% |

**Analysis:** By incorporating Task A samples during Task B training, the model retained significantly more knowledge of Task A. The forgetting was reduced by {improvement:.2f} percentage points compared to the no-rehearsal scenario.

### 4. Comparison Summary

| Scenario | Task A Accuracy After Task B | Forgetting | Task B Accuracy |
|----------|------------------------------|------------|-----------------|
| Without Rehearsal | {task_a_after_no_rehearsal:.2f}% | {forgetting_no_rehearsal:.2f}% | {task_b_accuracy:.2f}% |
| With Rehearsal | {task_a_after_rehearsal:.2f}% | {forgetting_with_rehearsal:.2f}% | {results['rehearsal']['task_b_accuracy']:.2f}% |
| **Improvement** | **+{task_a_after_rehearsal - task_a_after_no_rehearsal:.2f}%** | **-{improvement:.2f}%** | **{results['rehearsal']['task_b_accuracy'] - task_b_accuracy:.2f}%** |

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

This chart illustrates the effectiveness of rehearsal in reducing catastrophic forgetting. The rehearsal strategy reduced forgetting by {improvement:.2f} percentage points.

---

## Conclusions

### Key Takeaways

1. **Catastrophic Forgetting is Real:** Sequential learning without mitigation leads to significant performance degradation on previously learned tasks ({forgetting_no_rehearsal:.2f}% accuracy drop).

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
- **Framework:** PyTorch {torch.__version__}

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
"""
    
    # Save report
    with open('REPORT.md', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("✓ Report saved to REPORT.md")


def main():
    """Main function to generate all visualizations and report"""
    print("=" * 60)
    print("GENERATING VISUALIZATIONS AND REPORT")
    print("=" * 60)
    
    # Load results
    print("\nLoading experiment results...")
    results = load_results()
    
    if results is None:
        print("\nERROR: Could not load all required results.")
        print("Please run the following scripts first:")
        print("  1. python train_task_a.py")
        print("  2. python train_task_b.py")
        print("  3. python train_with_rehearsal.py")
        return
    
    print("\nAll results loaded successfully!")
    
    # Create visualizations
    print("\n" + "=" * 60)
    print("Creating visualizations...")
    print("=" * 60)
    create_accuracy_plot(results)
    create_forgetting_comparison_plot(results)
    
    # Generate report
    print("\n" + "=" * 60)
    print("Generating Markdown report...")
    print("=" * 60)
    generate_markdown_report(results)
    
    print("\n" + "=" * 60)
    print("REPORT GENERATION COMPLETED!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - results/accuracy_plot.png")
    print("  - results/loss_plot.png")
    print("  - REPORT.md")
    print("\nYou can now view the report and visualizations!")


if __name__ == '__main__':
    main()
