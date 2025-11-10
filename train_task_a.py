"""
Task A: Base MNIST Training
This script trains a simple neural network on MNIST digits 0-4.
The model will be saved and later used to demonstrate catastrophic forgetting.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import os

# Set random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Device configuration (CPU for lightweight execution)
device = torch.device('cpu')
print(f"Using device: {device}")


class SimpleNN(nn.Module):
    """
    Simple feedforward neural network for MNIST classification.
    Architecture: 784 -> 128 -> 64 -> 10
    """
    def __init__(self):
        super(SimpleNN, self).__init__()
        # Input layer: 28x28 = 784 pixels
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        # Output layer: 10 classes (digits 0-9)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        """Forward pass through the network"""
        # Flatten the input image
        x = x.view(-1, 784)
        # Hidden layers with ReLU activation
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        # Output layer (no activation, will use CrossEntropyLoss)
        x = self.fc3(x)
        return x


def get_task_a_data(batch_size=64):
    """
    Load MNIST dataset and filter for Task A (digits 0-4).
    
    Args:
        batch_size: Number of samples per batch
        
    Returns:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
    """
    # Transform: Convert to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
    ])
    
    # Download and load MNIST dataset
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Filter for Task A: digits 0-4
    train_indices = [i for i, (_, label) in enumerate(train_dataset) if label < 5]
    test_indices = [i for i, (_, label) in enumerate(test_dataset) if label < 5]
    
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)
    
    print(f"Task A - Training samples: {len(train_indices)}")
    print(f"Task A - Test samples: {len(test_indices)}")
    
    return train_loader, test_loader


def train_epoch(model, train_loader, criterion, optimizer, epoch):
    """
    Train the model for one epoch.
    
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
        # Move data to device
        data, target = data.to(device), target.to(device)
        
        # Zero the gradients
        optimizer.zero_grad()
        
        # Forward pass
        output = model(data)
        loss = criterion(output, target)
        
        # Backward pass and optimization
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        total_loss += loss.item()
        
        # Print progress every 100 batches
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.4f}')
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    print(f'Epoch {epoch} - Avg Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    return avg_loss


def evaluate(model, test_loader, criterion, task_name="Task A"):
    """
    Evaluate the model on test data.
    
    Args:
        model: Neural network model
        test_loader: DataLoader for test data
        criterion: Loss function
        task_name: Name of the task for logging
        
    Returns:
        accuracy: Test accuracy percentage
        avg_loss: Average test loss
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    print(f'{task_name} - Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%')
    
    return accuracy, avg_loss


def main():
    """Main training function for Task A"""
    print("=" * 60)
    print("TASK A: Training on MNIST digits 0-4")
    print("=" * 60)
    
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 5
    
    # Load data
    train_loader, test_loader = get_task_a_data(batch_size)
    
    # Initialize model, loss function, and optimizer
    model = SimpleNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"\nModel Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Training loop
    print(f"\nStarting training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        train_epoch(model, train_loader, criterion, optimizer, epoch)
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TASK A")
    print("=" * 60)
    accuracy, loss = evaluate(model, test_loader, criterion, "Task A")
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/task_a_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    
    # Save training results
    results = {
        'task_a_accuracy': accuracy,
        'task_a_loss': loss,
        'epochs': epochs,
        'learning_rate': learning_rate
    }
    torch.save(results, 'models/task_a_results.pth')
    print(f"Results saved to models/task_a_results.pth")
    
    print("\n" + "=" * 60)
    print("TASK A TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == '__main__':
    main()
