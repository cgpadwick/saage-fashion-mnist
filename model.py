import torch
import torch.nn as nn
import torch.nn.functional as F


class DropBlock(nn.Module):
    """Structured spatial dropout: drop contiguous regions from feature maps."""
    def __init__(self, block_size=3, drop_prob=0.15):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        gamma = self.drop_prob / (self.block_size ** 2)
        mask = torch.bernoulli(torch.full_like(x, gamma))
        mask = F.max_pool2d(mask, kernel_size=self.block_size,
                            stride=1, padding=self.block_size // 2)
        mask = 1 - mask
        return x * mask * (mask.numel() / mask.sum())


class PreActBlock(nn.Module):
    """Pre-activation Basic Residual Block (BN->ReLU->Conv->BN->ReLU->Conv)."""

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1,
                          stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if len(self.shortcut) > 0 else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class FashionMNISTClassifier(nn.Module):
    """CNN classifier for Fashion-MNIST with pre-activation residual blocks.

    Architecture:
      - Initial projection: Conv1(1→64) + BN + ReLU  (28×28)
      - Block 1a: PreActBlock 64→64,  stride=1        (28×28)
      - Block 1b: PreActBlock 64→64,  stride=1        (28×28)
      - Block 2a: PreActBlock 64→128, stride=2         (14×14)
      - Block 2b: PreActBlock 128→128, stride=1         (14×14)
      - Block 3: PreActBlock 128→256, stride=2        (7×7)
      - MaxPool(2)                                     (3×3)
      - FC(256×3×3 → 256) → ReLU → Dropout(0.5) → FC(256 → 10)
    """

    def __init__(self):
        super().__init__()
        # Initial projection: 1 → 64, 28×28 (no spatial downsampling)
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # Residual blocks with downsampling via strided convolutions
        self.layer1a = PreActBlock(64, 64, stride=1)   # 28×28 — first block
        self.layer1b = PreActBlock(64, 64, stride=1)   # 28×28 — second block
        self.layer2a = PreActBlock(64, 128, stride=2)  # 28→14 (existing)
        self.layer2b = PreActBlock(128, 128, stride=1) # 14×14 — second block (NEW)
        self.layer3 = PreActBlock(128, 256, stride=2)  # 14→7

        self.dropblock = DropBlock(block_size=3, drop_prob=0.15)

        # Final max-pool to match FC head dimensions (7→3)
        self.maxpool = nn.MaxPool2d(2)

        # FC head (same dimensions as original)
        self.fc1 = nn.Linear(256 * 3 * 3, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        # x: (B, 1, 28, 28)
        x = F.relu(self.bn1(self.conv1(x)))  # (B, 64, 28, 28)
        x = self.layer1a(x)                   # (B, 64, 28, 28)
        x = self.layer1b(x)                   # (B, 64, 28, 28)
        x = self.layer2a(x)                   # (B, 128, 14, 14)  — stride=2
        x = self.layer2b(x)                   # (B, 128, 14, 14)  — identity block (NEW)
        x = self.layer3(x)                    # (B, 256, 7, 7)
        x = self.dropblock(x)                 # ← DropBlock spatial regularization
        x = self.maxpool(x)                   # (B, 256, 3, 3)
        x = x.view(x.size(0), -1)             # (B, 2304)
        x = F.relu(self.fc1(x))               # (B, 256)
        x = self.dropout(x)
        x = self.fc2(x)                       # (B, 10)
        return x