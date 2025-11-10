# Neural Network Catastrophic Forgetting Experiment

A comprehensive educational project demonstrating **catastrophic forgetting** in neural networks and effective mitigation strategies using rehearsal. This project uses the MNIST dataset and PyTorch to illustrate how neural networks can "forget" previously learned tasks when learning new ones.

## 📚 Table of Contents

- [Overview](#overview)
- [What is Catastrophic Forgetting?](#what-is-catastrophic-forgetting)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Key Concepts](#key-concepts)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project demonstrates:

1. **Catastrophic Forgetting**: Training a neural network on sequential tasks causes it to forget previous knowledge
2. **Rehearsal Mitigation**: Mixing old and new data during training helps retain previous knowledge
3. **Quantitative Analysis**: Measuring and visualizing the forgetting phenomenon

### Experiment Design

- **Task A**: Classify MNIST digits 0-4
- **Task B**: Classify MNIST digits 5-9
- **Model**: Simple feedforward neural network (784 → 128 → 64 → 10)
- **Mitigation**: Rehearsal strategy with 20% Task A samples

## 🧠 What is Catastrophic Forgetting?

**Catastrophic forgetting** (also called catastrophic interference) is a phenomenon in neural networks where learning new information causes the network to abruptly and drastically forget previously learned information.

### Why Does It Happen?

- Neural networks learn by adjusting weights based on training data
- When trained on new data, weights are updated to minimize loss on the new task
- These updates can overwrite the weight configurations needed for previous tasks
- Result: Performance on old tasks degrades significantly

### Real-World Implications

- **Continual Learning Systems**: AI systems that need to learn new tasks over time
- **Personalized AI**: Models that adapt to individual users without forgetting general knowledge
- **Robotics**: Robots learning new skills while maintaining existing capabilities
- **Medical AI**: Diagnostic systems learning new diseases without forgetting existing ones

## 📁 Project Structure

```
Neural Network Forgeter/
├── train_task_a.py              # Train on Task A (digits 0-4)
├── train_task_b.py              # Train on Task B (digits 5-9) - demonstrates forgetting
├── train_with_rehearsal.py      # Train with rehearsal mitigation
├── generate_report.py           # Create visualizations and report
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── REPORT.md                    # Auto-generated experiment report
├── .gitignore                   # Git ignore file
├── models/                      # Saved models and results
│   ├── task_a_model.pth
│   ├── task_b_model.pth
│   ├── rehearsal_model.pth
│   ├── task_a_results.pth
│   ├── task_b_results.pth
│   └── rehearsal_results.pth
├── results/                     # Generated plots
│   ├── accuracy_plot.png
│   └── loss_plot.png
└── data/                        # MNIST dataset (auto-downloaded)
```

## 🚀 Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd "Neural Network Forgeter"
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

The required packages are:
- `torch==2.0.1` - PyTorch deep learning framework
- `torchvision==0.15.2` - Computer vision datasets and models
- `numpy==1.24.3` - Numerical computing
- `matplotlib==3.7.1` - Plotting and visualization

## 💻 Usage

### Quick Start (Run All Experiments)

Run the experiments in sequence:

```bash
# Step 1: Train on Task A (digits 0-4)
python train_task_a.py

# Step 2: Demonstrate catastrophic forgetting (train on Task B)
python train_task_b.py

# Step 3: Train with rehearsal mitigation
python train_with_rehearsal.py

# Step 4: Generate visualizations and report
python generate_report.py
```

### Individual Scripts

#### 1. Train Task A
```bash
python train_task_a.py
```
- Trains a neural network on MNIST digits 0-4
- Saves the trained model to `models/task_a_model.pth`
- Achieves ~99% accuracy on Task A
- Training time: ~2-3 minutes on CPU

#### 2. Demonstrate Catastrophic Forgetting
```bash
python train_task_b.py
```
- Loads the Task A model
- Trains on Task B (digits 5-9)
- Shows significant accuracy drop on Task A
- Demonstrates the forgetting phenomenon
- Training time: ~2-3 minutes on CPU

#### 3. Train with Rehearsal
```bash
python train_with_rehearsal.py
```
- Loads the Task A model
- Trains on Task B while mixing 20% Task A samples
- Shows reduced forgetting compared to no rehearsal
- Training time: ~2-3 minutes on CPU

#### 4. Generate Report
```bash
python generate_report.py
```
- Creates accuracy comparison plots
- Creates forgetting mitigation plots
- Generates comprehensive `REPORT.md`
- Saves plots to `results/` directory

### Expected Output

After running all scripts, you'll have:

- **Models**: Three trained models saved in `models/`
- **Plots**: Two visualization plots in `results/`
- **Report**: Comprehensive analysis in `REPORT.md`

## 📊 Results

### Typical Results

| Scenario | Task A Accuracy | Forgetting | Task B Accuracy |
|----------|----------------|------------|-----------------|
| Initial (Task A only) | ~99% | N/A | N/A |
| After Task B (no rehearsal) | ~40-60% | ~40-50% | ~98% |
| After Task B (with rehearsal) | ~85-95% | ~5-15% | ~98% |

### Key Findings

1. **Catastrophic Forgetting**: Without mitigation, the model forgets ~40-50% of Task A knowledge
2. **Rehearsal Effectiveness**: Rehearsal reduces forgetting by ~30-40 percentage points
3. **Task B Performance**: Both approaches achieve similar high accuracy on Task B (~98%)

### Visualizations

The project generates two main plots:

1. **Accuracy Comparison**: Shows performance across all scenarios
2. **Forgetting Mitigation**: Compares forgetting with and without rehearsal

See `REPORT.md` for detailed analysis and visualizations.

## 🔑 Key Concepts

### Catastrophic Forgetting
- Neural networks overwrite previous knowledge when learning new tasks
- Caused by weight updates that optimize for new data at the expense of old data
- Major challenge in continual learning and lifelong learning systems

### Rehearsal Strategy
- **Concept**: Mix old data with new data during training
- **Implementation**: Store representative samples from previous tasks
- **Benefit**: Maintains performance on old tasks while learning new ones
- **Trade-off**: Requires memory to store old samples

### Alternative Mitigation Strategies

1. **Elastic Weight Consolidation (EWC)**: Penalize changes to important weights
2. **Progressive Neural Networks**: Add new network columns for new tasks
3. **Learning Without Forgetting (LwF)**: Use knowledge distillation
4. **Memory Replay**: Store and replay experiences (similar to rehearsal)
5. **Dynamic Architectures**: Grow network capacity for new tasks

## 🎓 Educational Value

This project is designed for:

- **Students**: Learning about neural networks and continual learning
- **Researchers**: Understanding catastrophic forgetting mechanisms
- **Practitioners**: Implementing mitigation strategies in real applications
- **Educators**: Teaching about neural network limitations and solutions

### Code Features

- ✅ **Heavily Commented**: Every major line explained
- ✅ **Beginner-Friendly**: Clear variable names and structure
- ✅ **Reproducible**: Fixed random seed (42)
- ✅ **CPU-Optimized**: Runs on any computer without GPU
- ✅ **Modular**: Each script is self-contained and reusable

## 🤝 Contributing

Contributions are welcome! Here are some ideas:

- Implement additional mitigation strategies (EWC, LwF, etc.)
- Experiment with different architectures
- Test on other datasets (CIFAR-10, Fashion-MNIST)
- Add more visualization options
- Improve documentation

## 📝 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- **MNIST Dataset**: Yann LeCun and Corinna Cortes
- **PyTorch**: Facebook AI Research
- **Catastrophic Forgetting Research**: McCloskey & Cohen (1989), Robins (1995)

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Happy Learning! 🚀**

*Remember: Understanding the limitations of neural networks is just as important as understanding their capabilities.*
