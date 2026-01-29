"""Example: FastFD detection on CIFAR-10 with BadNets attack

This example demonstrates how to use FastFD to detect BadNets backdoor samples
on CIFAR-10 dataset.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
import sys
sys.path.append('..')
from fastfd import FastFD


def add_badnets_trigger(img, target_label=0):
    """Add BadNets trigger (white square in bottom-right corner)."""
    img_copy = img.clone()
    img_copy[:, -3:, -3:] = 1.0  # White square
    return img_copy


class PoisonedDataset(torch.utils.data.Dataset):
    """Dataset with backdoor trigger."""
    def __init__(self, dataset, target_label=0):
        self.dataset = dataset
        self.target_label = target_label

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        poisoned_img = add_badnets_trigger(img, self.target_label)
        return poisoned_img, self.target_label


def main():
    print("="*80)
    print("FastFD Detection Example: CIFAR-10 + BadNets")
    print("="*80)

    # Load CIFAR-10
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    print("\nLoading CIFAR-10 dataset...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )

    # Create validation set (use subset of training set)
    valset = Subset(trainset, range(5000))

    # Create test sets
    clean_testset = Subset(testset, range(1000))
    poisoned_testset = PoisonedDataset(Subset(testset, range(1000, 2000)))

    print(f"Validation set: {len(valset)} samples")
    print(f"Clean test set: {len(clean_testset)} samples")
    print(f"Poisoned test set: {len(poisoned_testset)} samples")

    # Load backdoored model (you need to train or load your own model)
    print("\nLoading backdoored model...")
    # model = torch.load('path/to/your/backdoored_model.pth')
    # For demonstration, we'll use a simple model
    from torchvision.models import resnet18
    model = resnet18(num_classes=10)
    model.eval()

    # Initialize FastFD
    print("\nInitializing FastFD detector...")
    detector = FastFD(
        model=model,
        valset=valset,
        filter_unstable_layers=True,
        cv_threshold=0.3,
        verbose=True,
        seed=666
    )

    # Test detection performance
    print("\n" + "="*80)
    print("Testing FastFD Detection Performance")
    print("="*80)

    results = detector.test(clean_testset, poisoned_testset)

    print("\n" + "="*80)
    print("Detection Results")
    print("="*80)
    print(f"True Positive Rate (TPR): {results['TPR']:.2f}%")
    print(f"False Positive Rate (FPR): {results['FPR']:.2f}%")
    print(f"AUC: {results['AUC']:.4f}")
    print(f"F1 Score: {results['F1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP (True Positive): {results['TP']}")
    print(f"  TN (True Negative): {results['TN']}")
    print(f"  FP (False Positive): {results['FP']}")
    print(f"  FN (False Negative): {results['FN']}")
    print("="*80)


if __name__ == '__main__':
    main()
