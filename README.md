# FastFD: Fast Feature Deviation-based Backdoor Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.7+-red.svg)](https://pytorch.org/)

## Overview

FastFD is a fast backdoor detection method based on BatchNorm layer feature deviations for detecting backdoor samples in deep learning models.

### Key Features

- **Fast and Efficient**: Vectorized operations, suitable for real-time detection
- **High Accuracy**: Effective against various backdoor attacks (BadNets, Blended, WaNet, etc.)
- **Statistical Robustness**: Uses median and MAD, insensitive to outliers
- **Easy to Use**: Simple API with minimal configuration

## Project Structure

```
FastFD_backdoor/
├── fastfd.py              # Core implementation (~600 lines)
├── __init__.py            # Package initialization
├── setup.py               # Installation script
├── requirements.txt       # Dependencies
│
├── README.md              # This file
├── LICENSE                # MIT License
├── .gitignore             # Git ignore rules
│
├── examples/              # Usage examples
│   ├── example_cifar10.py    # CIFAR-10 + BadNets example
│   └── example_custom.py     # Custom dataset example
│
└── tests/                 # Unit tests
    └── test_fastfd.py        # Test cases
```

## Installation

### Requirements

- Python >= 3.7
- PyTorch >= 1.7
- NumPy >= 1.19
- scikit-learn >= 0.24

### Installation Steps

```bash
git clone https://github.com/backdoor-DP/FastFD_backdoor.git
cd FastFD_backdoor
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

## Quick Start

### Basic Usage

```python
import torch
from fastfd import FastFD

# 1. Load backdoored model
model = torch.load('backdoored_model.pth')
model.eval()

# 2. Prepare validation set (can contain some poisoned samples)
valset = ...  # Your validation dataset

# 3. Initialize FastFD detector
detector = FastFD(
    model=model,
    valset=valset,
    verbose=True  # Show detailed information
)

# 4. Test detection performance
clean_testset = ...      # Clean test set
poisoned_testset = ...   # Poisoned test set

results = detector.test(clean_testset, poisoned_testset)

# 5. View results
print(f"True Positive Rate (TPR): {results['TPR']:.2f}%")
print(f"False Positive Rate (FPR): {results['FPR']:.2f}%")
print(f"AUC: {results['AUC']:.4f}")
print(f"F1 Score: {results['F1']:.4f}")
```

### Detecting Individual Samples

```python
# Get anomaly scores
scores = detector.get_scores(dataset)
print(f"Mean score: {scores.mean():.4f}")
print(f"Max score: {scores.max():.4f}")

# Detect backdoor samples
predictions = detector.detect(dataset)  # Returns boolean array
num_backdoor = predictions.sum()
print(f"Detected {num_backdoor} backdoor samples")

# Process each sample
for idx, (score, is_backdoor) in enumerate(zip(scores, predictions)):
    if is_backdoor:
        print(f"Sample {idx}: Backdoor (score={score:.4f})")
```

## API Reference

### FastFD Class

```python
FastFD(model, valset=None, filter_unstable_layers=True,
       cv_threshold=0.3, use_min_value=False, verbose=False,
       seed=666, deterministic=False, device=None,
       merge_group_size=10, num_merged_samples=0)
```

#### Parameters

**Required:**
- `model` (nn.Module): The backdoored model to inspect

**Optional:**
- `valset` (Dataset): Validation set for calibration, can contain some poisoned samples
- `filter_unstable_layers` (bool): Whether to filter unstable BN layers, default True
- `cv_threshold` (float): Coefficient of variation threshold for layer filtering, default 0.3
- `use_min_value` (bool): Use minimum instead of maximum activation, default False
- `verbose` (bool): Print detailed information, default False
- `seed` (int): Random seed, default 666
- `deterministic` (bool): Use deterministic algorithms, default False
- `device` (torch.device): Device to run on, default None (auto-detect)
- `merge_group_size` (int): Number of samples per merged group, default 10
- `num_merged_samples` (int): Total number of merged samples, 0 for auto mode, default 0

#### Main Methods

**1. test(testset, poisoned_testset)**

Test detection performance.

- **Parameters:**
  - `testset`: Clean test set
  - `poisoned_testset`: Poisoned test set
- **Returns:** Dictionary containing:
  - `'TPR'`: True Positive Rate (%)
  - `'FPR'`: False Positive Rate (%)
  - `'AUC'`: Area Under ROC Curve
  - `'F1'`: F1 Score
  - `'TP'`, `'TN'`, `'FP'`, `'FN'`: Confusion matrix values

**2. get_scores(dataset)**

Compute anomaly scores for all samples in the dataset.

- **Parameters:** `dataset` - Dataset to compute scores for
- **Returns:** NumPy array of anomaly scores for each sample

**3. detect(dataset)**

Detect backdoor samples in the dataset.

- **Parameters:** `dataset` - Dataset to detect
- **Returns:** Boolean array (True=backdoor, False=clean)

## Algorithm

### Detection Process

**1. Calibration Phase (using validation set):**
- Sample merging: Average multiple samples to create robust baseline
- Feature extraction: Extract activations from all BatchNorm layers
- Layer filtering: Filter unstable layers based on coefficient of variation
- Statistics computation: Compute median and MAD for each layer
- Threshold selection: Use 95th percentile of merged samples as threshold
- Adaptive power: Automatically select optimal activation power (1-5)

**2. Detection Phase (test samples):**
- Feature extraction: Extract BatchNorm layer activations
- Compute z-scores: `z = 0.6745 × (x - median) / MAD`
- Compute L2 norm: `score = ||z||_2 / √K`
- Decision: score > threshold → backdoor sample

### Mathematical Foundation

**Modified z-score:**
```
z_i = 0.6745 × (x_i - median_i) / MAD_i
```

Where:
- `x_i`: Activation value for layer i
- `median_i`: Median of calibration activations for layer i
- `MAD_i`: Median Absolute Deviation for layer i
- `0.6745`: Constant for consistency with standard deviation

**Anomaly score:**
```
score = ||z||_2 / √K = sqrt(z₁² + z₂² + ... + zₖ²) / √K
```

Where K is the number of selected BatchNorm layers.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Contact

- GitHub Issues: [Issues](https://github.com/backdoor-DP/FastFD_backdoor/issues)
- Email: dingpeng9921@163.com
