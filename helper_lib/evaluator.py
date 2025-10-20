import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def evaluate_model(model: nn.Module, data_loader: DataLoader, criterion: nn.Module, device: str = 'cpu'):
    model.to(device)
    model.eval() 

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad(): 
        for data in data_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(data_loader)
    accuracy = 100 * correct / total
    
    print(f"Accuracy on the test set: {accuracy:.2f}%")
    print(f"Average loss on the test set: {avg_loss:.3f}")
    
    return avg_loss, accuracy