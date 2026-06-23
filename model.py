import torch
import torch.nn as nn
import torch.nn.functional as F


class FashionMNISTClassifier(nn.Module):
    """CNN classifier for Fashion-MNIST (1x28x28 grayscale, 10 classes)."""

    def __init__(self):
        super().__init__()
        # Block 1: 1 -> 32, 28x28 -> 14x14
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # Block 2: 32 -> 64, 14x14 -> 7x7
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # Block 3: 64 -> 128, 7x7 -> 4x4 (after pool from 7->3... actually 7->3 with pool(2) then 3->... 
        # Let me recalc: after conv2 -> bn2 -> pool(2): 14->7. Then conv3: 7->7 (pad=1), pool(2): 7->3.
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        # After conv3 -> pool(2): 7 -> 3. So 128*3*3 = 1152 features
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        # x: (B, 1, 28, 28)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)  # 28 -> 14
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)  # 14 -> 7
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)  # 7 -> 3
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x