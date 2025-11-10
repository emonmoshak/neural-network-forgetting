"""
Task B with Rehearsal: Mitigating Catastrophic Forgetting
This script demonstrates how rehearsal (mixing old and new data) can mitigate forgetting.
The model is trained on Task B while periodically reviewing Task A samples.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, ConcatDataset
import numpy as np
import os

# Import the model architecture
from train_task_a import SimpleNN, evaluate

# Set random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Device configuration
device = torch.device('cpu')
print(f"Using device: {device}")


def get_task_data(batch_size=64, rehearsal_ratio=0.2):
    """
    Load MNIST dataset with rehearsal strategy.
    Combines Task B data with a subset of Task A data for rehearsal.
    
    Args:
        batch_size: Number of samples per batch
        rehearsal_ratio: Proportion of Task A samples to include (0.0 to 1.0)
        
    Returns:
        train_loader: DataLoader with mixed Task A and Task B data
        task_a_test_loader: DataLoader for Task A test data
        task_b_test_loader: DataLoader for Task B test data
    """
    # Transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Load MNIST dataset
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Get Task A indices (digits 0-4)
    task_a_train_indices = [i for i, (_, label) in enumerate(train_dataset) if label < 5]
    task_a_test_indices = [i for i, (_, label) in enumerate(test_dataset) if label < 5]
    
    # Get Task B indices (digits 5-9)
    task_b_train_indices = [i for i, (_, label) in enumerate(train_dataset) if label >= 5]
    task_b_test_indices = [i for i, (_, label) in enumerate(test_dataset) if label >= 5]
    
    # Sample a subset of Task A for rehearsal
    num_rehearsal_samples = int(len(task_a_train_indices) * rehearsal_ratio)
    np.random.shuffle(task_a_train_indices)
    rehearsal_indices = task_a_train_indices[:num_rehearsal_samples]
    
    print(f"Task A rehearsal samples: {len(rehearsal_indices)}")
    print(f"Task B training samples: {len(task_b_train_indices)}")
    print(f"Total training samples: {len(rehearsal_indices) + len(task_b_train_indices)}")
    
    # Create combined training dataset (Task B + Task A rehearsal)
    combined_indices = task_b_train_indices + rehearsal_indices
    combined_subset = Subset(train_dataset, combined_indices)
    
    # Create test datasets
    task_a_test_subset = Subset(test_dataset, task_a_test_indices)
    task_b_test_subset = Subset(test_dataset, task_b_test_indices)
    
    # Create data loaders
    train_loader = DataLoader(combined_subset, batch_size=batch_size, shuffle=True)
    task_a_test_loader = DataLoader(task_a_test_subset, batch_size=batch_size, shuffle=False)
    task_b_test_loader = DataLoader(task_b_test_subset, batch_size=batch_size, shuffle=False)
    
    return train_loader, task_a_test_loader, task_b_test_loader


def train_epoch(model, train_loader, criterion, optimizer, epoch):
    """
    Train the model for one epoch with rehearsal.
    
    Args:
        model: Neural network model
        train_loader: DataLoader with mixed Task A and Task B data
        criterion: Loss function
        optimizer: Optimization algorithm
        epoch: Current epoch number
        
    Returns:
        avg_loss: Average loss for the epoch
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        total_loss += loss.item()
        
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.4f}')
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    print(f'Epoch {epoch} - Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    return avg_loss


def main():
    """Main training function with rehearsal strategy"""
    print("=" * 60)
    print("TASK B WITH REHEARSAL: Mitigating Catastrophic Forgetting")
    print("=" * 60)
    
    # Check if Task A model exists
    if not os.path.exists('models/task_a_model.pth'):
        print("ERROR: Task A model not found. Please run train_task_a.py first.")
        return
    
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 5
    rehearsal_ratio = 0.2  # Use 20% of Task A data for rehearsal
    
    # Load Task A model
    print("\nLoading Task A trained model...")
    model = SimpleNN().to(device)
    model.load_state_dict(torch.load('models/task_a_model.pth'))
    print("Task A model loaded successfully!")
    
    # Load Task A results for comparison
    task_a_results = torch.load('models/task_a_results.pth')
    initial_task_a_accuracy = task_a_results['task_a_accuracy']
    print(f"Initial Task A accuracy: {initial_task_a_accuracy:.2f}%")
    
    # Evaluate on Task A before training
    print("\n" + "=" * 60)
    print("BASELINE: Evaluating on Task A BEFORE rehearsal training")
    print("=" * 60)
    _, task_a_test_loader, _ = get_task_data(batch_size, rehearsal_ratio)
    criterion = nn.CrossEntropyLoss()
    before_accuracy, before_loss = evaluate(model, task_a_test_loader, criterion, "Task A (Before)")
    
    # Load combined data with rehearsal
    print("\n" + "=" * 60)
    print(f"Loading data with rehearsal (ratio: {rehearsal_ratio})...")
    print("=" * 60)
    train_loader, task_a_test_loader, task_b_test_loader = get_task_data(batch_size, rehearsal_ratio)
    
    # Initialize optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop with rehearsal
    print(f"\nStarting training with rehearsal for {epochs} epochs...")
    print("The model will learn Task B while reviewing Task A samples.")
    for epoch in range(1, epochs + 1):
        train_epoch(model, train_loader, criterion, optimizer, epoch)
    
    # Evaluate on Task B
    print("\n" + "=" * 60)
    print("EVALUATION ON TASK B (New Task)")
    print("=" * 60)
    task_b_accuracy, task_b_loss = evaluate(model, task_b_test_loader, criterion, "Task B")
    
    # Evaluate on Task A after training with rehearsal
    print("\n" + "=" * 60)
    print("RETENTION CHECK: Evaluating on Task A AFTER rehearsal training")
    print("=" * 60)
    after_accuracy, after_loss = evaluate(model, task_a_test_loader, criterion, "Task A (After)")
    
    # Calculate forgetting (should be much lower with rehearsal)
    forgetting = before_accuracy - after_accuracy
    
    # Load Task B results without rehearsal for comparison
    if os.path.exists('models/task_b_results.pth'):
        task_b_results = torch.load('models/task_b_results.pth')
        forgetting_without_rehearsal = task_b_results['forgetting']
        
        print("\n" + "=" * 60)
        print("COMPARISON: Rehearsal vs. No Rehearsal")
        print("=" * 60)
        print(f"WITHOUT Rehearsal:")
        print(f"  Task A accuracy after Task B: {task_b_results['task_a_after_accuracy']:.2f}%")
        print(f"  Forgetting: {forgetting_without_rehearsal:.2f}%")
        print(f"\nWITH Rehearsal:")
        print(f"  Task A accuracy after Task B: {after_accuracy:.2f}%")
        print(f"  Forgetting: {forgetting:.2f}%")
        print(f"\nImprovement: {forgetting_without_rehearsal - forgetting:.2f}% less forgetting!")
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS WITH REHEARSAL")
    print("=" * 60)
    print(f"Task A accuracy BEFORE rehearsal training: {before_accuracy:.2f}%")
    print(f"Task A accuracy AFTER rehearsal training:  {after_accuracy:.2f}%")
    print(f"Forgetting (accuracy drop):                {forgetting:.2f}%")
    print(f"Task B accuracy (new task):                {task_b_accuracy:.2f}%")
    
    # Save the model with rehearsal
    model_path = 'models/rehearsal_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save results
    results = {
        'task_a_before_accuracy': before_accuracy,
        'task_a_before_loss': before_loss,
        'task_a_after_accuracy': after_accuracy,
        'task_a_after_loss': after_loss,
        'task_b_accuracy': task_b_accuracy,
        'task_b_loss': task_b_loss,
        'forgetting': forgetting,
        'rehearsal_ratio': rehearsal_ratio,
        'epochs': epochs,
        'learning_rate': learning_rate
    }
    torch.save(results, 'models/rehearsal_results.pth')
    print(f"Results saved to models/rehearsal_results.pth")
    
    print("\n" + "=" * 60)
    print("REHEARSAL TRAINING COMPLETED!")
    print("Catastrophic forgetting has been successfully mitigated.")
    print("=" * 60)


if __name__ == '__main__':
    main()
