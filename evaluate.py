import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import numpy as np

from model import FashionMNISTClassifier


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best.pt')
    parser.add_argument('--split', type=str, choices=['val', 'test'], default='val')
    parser.add_argument('--data-path', type=str, default='data')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    if args.split == 'val':
        # Use the identical 80/20 validation split as train.py
        full_dataset = datasets.FashionMNIST(
            root=args.data_path, train=True, download=False, transform=transform
        )
        n_total = len(full_dataset)
        indices = list(range(n_total))
        np.random.seed(42)
        np.random.shuffle(indices)
        split = int(n_total * 0.2)
        val_indices = indices[:split]

        loader = DataLoader(
            full_dataset, batch_size=64,
            sampler=SubsetRandomSampler(val_indices),
            num_workers=2, pin_memory=True
        )
    else:
        # Test split (true held-out test set)
        test_dataset = datasets.FashionMNIST(
            root=args.data_path, train=False, download=False, transform=transform
        )
        loader = DataLoader(
            test_dataset, batch_size=64,
            shuffle=False, num_workers=2, pin_memory=True
        )

    # Load model
    model = FashionMNISTClassifier().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, pred = output.max(1)
            correct += pred.eq(target).sum().item()
            total += data.size(0)

    accuracy_value = correct / total
    print(f"Accuracy ({args.split}): {accuracy_value:.4f}")

    os.makedirs('.', exist_ok=True)
    with open('eval_results.json', 'w') as f:
        json.dump({
            "metric_name": "accuracy",
            "value": accuracy_value,
            "split": args.split
        }, f)


if __name__ == '__main__':
    main()