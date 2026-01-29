"""Unit tests for FastFD."""

import unittest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import sys
sys.path.append('..')
from fastfd import FastFD


class SimpleModel(nn.Module):
    """Simple model for testing."""
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16 * 16 * 16, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestFastFD(unittest.TestCase):
    """Test cases for FastFD."""

    def setUp(self):
        """Set up test fixtures."""
        self.model = SimpleModel()
        self.model.eval()

        # Create dummy datasets
        self.num_samples = 100
        self.img_size = 32
        self.num_classes = 10

        clean_data = torch.randn(self.num_samples, 3, self.img_size, self.img_size)
        clean_labels = torch.randint(0, self.num_classes, (self.num_samples,))
        self.valset = TensorDataset(clean_data, clean_labels)

        clean_test_data = torch.randn(50, 3, self.img_size, self.img_size)
        clean_test_labels = torch.randint(0, self.num_classes, (50,))
        self.clean_testset = TensorDataset(clean_test_data, clean_test_labels)

        poisoned_data = torch.randn(50, 3, self.img_size, self.img_size)
        poisoned_data[:, :, -3:, -3:] = 1.0
        poisoned_labels = torch.zeros(50, dtype=torch.long)
        self.poisoned_testset = TensorDataset(poisoned_data, poisoned_labels)

    def test_initialization(self):
        """Test FastFD initialization."""
        detector = FastFD(
            model=self.model,
            valset=self.valset,
            verbose=False
        )
        self.assertIsNotNone(detector.threshold)
        self.assertIsNotNone(detector.medians)
        self.assertIsNotNone(detector.mads)

    def test_bn_layer_detection(self):
        """Test BatchNorm layer detection."""
        detector = FastFD(
            model=self.model,
            valset=None,
            verbose=False
        )
        self.assertGreater(len(detector.bn_layers), 0)
        self.assertEqual(len(detector.bn_layers), len(detector.layer_names))

    def test_calibration(self):
        """Test calibration process."""
        detector = FastFD(
            model=self.model,
            valset=self.valset,
            verbose=False
        )
        self.assertIsNotNone(detector.threshold)
        self.assertGreater(detector.threshold, 0)

    def test_detection(self):
        """Test detection functionality."""
        detector = FastFD(
            model=self.model,
            valset=self.valset,
            verbose=False
        )

        results = detector.test(self.clean_testset, self.poisoned_testset)

        self.assertIn('TPR', results)
        self.assertIn('FPR', results)
        self.assertIn('AUC', results)
        self.assertIn('F1', results)
        self.assertGreaterEqual(results['TPR'], 0)
        self.assertLessEqual(results['TPR'], 100)
        self.assertGreaterEqual(results['FPR'], 0)
        self.assertLessEqual(results['FPR'], 100)

    def test_get_scores(self):
        """Test score computation."""
        detector = FastFD(
            model=self.model,
            valset=self.valset,
            verbose=False
        )

        scores = detector.get_scores(self.clean_testset)
        self.assertEqual(len(scores), len(self.clean_testset))
        self.assertTrue(all(score >= 0 for score in scores))

    def test_detect(self):
        """Test detect method."""
        detector = FastFD(
            model=self.model,
            valset=self.valset,
            verbose=False
        )

        predictions = detector.detect(self.clean_testset)
        self.assertEqual(len(predictions), len(self.clean_testset))
        self.assertTrue(all(isinstance(pred, (bool, bool)) for pred in predictions))

    def test_reproducibility(self):
        """Test reproducibility with same seed."""
        detector1 = FastFD(
            model=self.model,
            valset=self.valset,
            seed=42,
            verbose=False
        )

        detector2 = FastFD(
            model=self.model,
            valset=self.valset,
            seed=42,
            verbose=False
        )

        scores1 = detector1.get_scores(self.clean_testset)
        scores2 = detector2.get_scores(self.clean_testset)

        self.assertTrue(torch.allclose(
            torch.tensor(scores1),
            torch.tensor(scores2),
            rtol=1e-5
        ))


if __name__ == '__main__':
    unittest.main()
