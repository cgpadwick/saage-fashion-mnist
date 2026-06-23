import torchvision.datasets as datasets

# Download Fashion-MNIST train and test splits
train_set = datasets.FashionMNIST(root="data", train=True, download=True)
test_set = datasets.FashionMNIST(root="data", train=False, download=True)

print(f"Train examples: {len(train_set)}")
print(f"Test examples: {len(test_set)}")