import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np

from model import FashionMNISTClassifier


def get_data_loaders(data_path, batch_size=64, val_split=0.2, seed=42):
    """Create train/val loaders using a fixed seed 80/20 split."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))  # precomputed Fashion-MNIST stats
    ])

    full_dataset = datasets.FashionMNIST(
        root=data_path, train=True, download=False, transform=transform
    )

    n_total = len(full_dataset)
    indices = list(range(n_total))
    np.random.seed(seed)
    np.random.shuffle(indices)

    split = int(n_total * val_split)
    train_indices, val_indices = indices[split:], indices[:split]

    train_loader = DataLoader(
        full_dataset, batch_size=batch_size,
        sampler=SubsetRandomSampler(train_indices),
        num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        full_dataset, batch_size=batch_size,
        sampler=SubsetRandomSampler(val_indices),
        num_workers=2, pin_memory=True
    )

    return train_loader, val_loader


def accuracy(output, target):
    _, pred = output.max(1)
    return pred.eq(target).float().mean().item()


def mixup_data(x, y, alpha=0.2, device=None):
    """Blend two random samples and their labels (convex combination)."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        data, targets_a, targets_b, lam = mixup_data(data, target, alpha=0.2, device=device)
        output = model(data)
        loss = mixup_criterion(criterion, output, targets_a, targets_b, lam)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * data.size(0)
        # For mixup, we compute accuracy using the original target for logging
        _, pred = output.max(1)
        correct += pred.eq(target).sum().item()
        total += data.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            running_loss += loss.item() * data.size(0)
            _, pred = output.max(1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--data-path', type=str, default='data')
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    # Data loaders — compute steps_per_epoch for OneCycleLR
    train_loader, val_loader = get_data_loaders(args.data_path)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs

    # Model, optimizer, criterion
    model = FashionMNISTClassifier().to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.02,
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=100.0,
        three_phase=False
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    log_file = 'logs/training.log'

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scheduler=scheduler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        line = (f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(line)

        with open(log_file, 'a') as f:
            f.write(line + '\n')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best.pt'))
            print(f"  -> New best model saved (val_acc={best_val_acc:.4f})")

    print(f"Training complete. Best val_acc: {best_val_acc:.4f}")


if __name__ == '__main__':
    main()