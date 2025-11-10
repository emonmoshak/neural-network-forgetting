"""
Task B: Training on New Data and Demonstrating Catastrophic Forgetting
This script loads the Task A trained model and trains it on digits 5-9.
It demonstrates catastrophic forgetting by showing performance degradation on Task A.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import os

# Import the model architecture from Task A
from train_task_a import SimpleNN, evaluate

# Set random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Device configuration
device = torch.device('cpu')
print(f"Using device: {device}")


def get_task_b_data(batch_size=64):
    """
    Load MNIST dataset and filter for Task B (digits 5-9).
    
    Args:
        batch_size: Number of samples per batch
        
    Returns:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
    """
    # Transform: Convert to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Load MNIST dataset
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Filter for Task B: digits 5-9
    train_indices = [i for i, (_, label) in enumerate(train_dataset) if label >= 5]
    test_indices = [i for i, (_, label) in enumerate(test_dataset) if label >= 5]
    
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    print(f"Task B - Training samples: {len(train_indices)}")
    print(f"Task B - Test samples: {len(test_indices)}")
    
    return train_loader, test_loader


def get_task_a_test_data(batch_size=64):
    """
    Get Task A test data to evaluate forgetting.
    
    Args:
        batch_size: Number of samples per batch
        
    Returns:
        test_loader: DataLoader for Task A test data
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Filter for Task A: digits 0-4
    test_indices = [i for i, (_, label) in enumerate(test_dataset) if label < 5]
    test_subset = Subset(test_dataset, test_indices)
    
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    return test_loader


def train_epoch(model, train_loader, criterion, optimizer, epoch):
    """
    Train the model for one epoch on Task B.
    
    Args:
        model: Neural network model
        train_loader: DataLoader for training data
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
    """Main training function for Task B with forgetting demonstration"""
    print("=" * 60)
    print("TASK B: Training on MNIST digits 5-9")
    print("Demonstrating Catastrophic Forgetting")
    print("=" * 60)
    
    # Check if Task A model exists
    if not os.path.exists('models/task_a_model.pth'):
        print("ERROR: Task A model not found. Please run train_task_a.py first.")
        return
    
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 5
    
    # Load Task A model
    print("\nLoading Task A trained model...")
    model = SimpleNN().to(device)
    model.load_state_dict(torch.load('models/task_a_model.pth'))
    print("Task A model loaded successfully!")
    
    # Load Task A results
    task_a_results = torch.load('models/task_a_results.pth')
    initial_task_a_accuracy = task_a_results['task_a_accuracy']
    print(f"Initial Task A accuracy: {initial_task_a_accuracy:.2f}%")
    
    # Evaluate on Task A before training on Task B
    print("\n" + "=" * 60)
    print("BASELINE: Evaluating on Task A BEFORE Task B training")
    print("=" * 60)
    task_a_test_loader = get_task_a_test_data(batch_size)
    criterion = nn.CrossEntropyLoss()
    before_accuracy, before_loss = evaluate(model, task_a_test_loader, criterion, "Task A (Before)")
    
    # Load Task B data
    print("\n" + "=" * 60)
    print("Loading Task B data...")
    print("=" * 60)
    train_loader, test_loader = get_task_b_data(batch_size)
    
    # Initialize optimizer for Task B training
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop for Task B
    print(f"\nStarting Task B training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        train_epoch(model, train_loader, criterion, optimizer, epoch)
    
    # Evaluate on Task B
    print("\n" + "=" * 60)
    print("EVALUATION ON TASK B (New Task)")
    print("=" * 60)
    task_b_accuracy, task_b_loss = evaluate(model, test_loader, criterion, "Task B")
    
    # Evaluate on Task A after training on Task B (demonstrate forgetting)
    print("\n" + "=" * 60)
    print("CATASTROPHIC FORGETTING: Evaluating on Task A AFTER Task B training")
    print("=" * 60)
    after_accuracy, after_loss = evaluate(model, task_a_test_loader, criterion, "Task A (After)")
    
    # Calculate forgetting
    forgetting = before_accuracy - after_accuracy
    print("\n" + "=" * 60)
    print("FORGETTING ANALYSIS")
    print("=" * 60)
    print(f"Task A accuracy BEFORE Task B training: {before_accuracy:.2f}%")
    print(f"Task A accuracy AFTER Task B training:  {after_accuracy:.2f}%")
    print(f"Forgetting (accuracy drop):             {forgetting:.2f}%")
    print(f"Task B accuracy (new task):             {task_b_accuracy:.2f}%")
    
    # Save the model after Task B training
    model_path = 'models/task_b_model.pth'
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
        'epochs': epochs,
        'learning_rate': learning_rate
    }
    torch.save(results, 'models/task_b_results.pth')
    print(f"Results saved to models/task_b_results.pth")
    
    print("\n" + "=" * 60)
    print("TASK B TRAINING COMPLETED!")
    print("Catastrophic forgetting has been demonstrated.")
    print("=" * 60)


if __name__ == '__main__':
    main()
