"""Example: Using FastFD with custom dataset and model

This example shows how to use FastFD with your own dataset and model.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import sys
sys.path.append('..')
from fastfd import FastFD


class CustomDataset(Dataset):
    """Example custom dataset."""
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class CustomModel(nn.Module):
    """Example model with BatchNorm layers."""
    def __init__(self, num_classes=10):
        super(CustomModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def main():
    print("="*80)
    print("FastFD Detection Example: Custom Dataset and Model")
    print("="*80)

    # Create dummy data for demonstration
    print("\nCreating dummy dataset...")
    num_samples = 1000
    img_size = 32
    num_classes = 10

    # Random data
    clean_data = torch.randn(num_samples, 3, img_size, img_size)
    clean_labels = torch.randint(0, num_classes, (num_samples,))

    # Poisoned data (add some pattern)
    poisoned_data = torch.randn(num_samples, 3, img_size, img_size)
    poisoned_data[:, :, -3:, -3:] = 1.0  # Add trigger
    poisoned_labels = torch.zeros(num_samples, dtype=torch.long)  # Target label

    # Create datasets
    valset = CustomDataset(clean_data[:500], clean_labels[:500])
    clean_testset = CustomDataset(clean_data[500:750], clean_labels[500:750])
    poisoned_testset = CustomDataset(poisoned_data[:250], poisoned_labels[:250])

    print(f"Validation set: {len(valset)} samples")
    print(f"Clean test set: {len(clean_testset)} samples")
    print(f"Poisoned test set: {len(poisoned_testset)} samples")

    # Create model
    print("\nCreating model...")
    model = CustomModel(num_classes=num_classes)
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

    # Test detection
    print("\n" + "="*80)
    print("Testing FastFD Detection")
    print("="*80)

    results = detector.test(clean_testset, poisoned_testset)

    print("\n" + "="*80)
    print("Detection Results")
    print("="*80)
    print(f"TPR: {results['TPR']:.2f}%")
    print(f"FPR: {results['FPR']:.2f}%")
    print(f"AUC: {results['AUC']:.4f}")
    print(f"F1: {results['F1']:.4f}")
    print("="*80)

    # Example: Detect individual samples
    print("\n" + "="*80)
    print("Example: Detecting Individual Samples")
    print("="*80)

    # Get scores for clean samples
    clean_scores = detector.get_scores(clean_testset)
    print(f"\nClean samples - Score statistics:")
    print(f"  Mean: {clean_scores.mean():.4f}")
    print(f"  Std: {clean_scores.std():.4f}")
    print(f"  Max: {clean_scores.max():.4f}")

    # Get scores for poisoned samples
    poisoned_scores = detector.get_scores(poisoned_testset)
    print(f"\nPoisoned samples - Score statistics:")
    print(f"  Mean: {poisoned_scores.mean():.4f}")
    print(f"  Std: {poisoned_scores.std():.4f}")
    print(f"  Max: {poisoned_scores.max():.4f}")

    print(f"\nDetection threshold: {detector.threshold:.4f}")

    # Detect samples
    clean_predictions = detector.detect(clean_testset)
    poisoned_predictions = detector.detect(poisoned_testset)

    print(f"\nClean samples detected as poisoned: {clean_predictions.sum()}/{len(clean_predictions)}")
    print(f"Poisoned samples detected as poisoned: {poisoned_predictions.sum()}/{len(poisoned_predictions)}")
    print("="*80)


if __name__ == '__main__':
    main()
