import torch.nn as nn

# Assignment's CNN architecture
class AssignmentCNN(nn.Module):
    def __init__(self):
        super(AssignmentCNN, self).__init__()
        # Input: 64x64x3
        # Conv2D -> ReLU -> MaxPool
        self.conv_layer1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Output size: 32x32x16
        )
        # Conv2D -> ReLU -> MaxPool
        self.conv_layer2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Output size: 16x16x32
        )
        # Flatten -> FC -> ReLU -> FC
        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 100),
            nn.ReLU(),
            nn.Linear(100, 10) # 10 output classes for CIFAR-10
        )

    def forward(self, x):
        x = self.conv_layer1(x)
        x = self.conv_layer2(x)
        x = self.fc_layer(x)
        return x

def get_model(model_name: str):
    if model_name == "AssignmentCNN":
        return AssignmentCNN()
    else:
        raise ValueError(f"Unknown model name: {model_name}. Only 'AssignmentCNN' is supported.")