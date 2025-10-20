import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_data_loader(data_dir: str, batch_size: int = 32, train: bool = True, download: bool = True):
    """
    Creates a data loader for the CIFAR10 dataset.
    """
    transform = transforms.Compose([
        transforms.Resize((64, 64)),  # Resize images to 64x64 for the AssignmentCNN
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalize tensors
    ])

    dataset = datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=download,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train  # Shuffle only for training set
    )
    
    return loader