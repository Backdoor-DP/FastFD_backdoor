"""FastFD: Fast Feature Deviation-based Backdoor Detection

A fast and effective backdoor detection method based on BatchNorm layer feature deviations.

Reference:
    [Your Paper Title]
    [Authors]
    [Conference/Journal, Year]
"""

import os
import random
import torch
import numpy as np
import torch.nn as nn
from sklearn import metrics


class FastFD:
    """Fast Feature Deviation-based Backdoor Detection.

    FastFD detects backdoor samples by analyzing feature deviations in BatchNorm layers.

    Key Features:
        - Statistical robustness: Uses median and MAD (Median Absolute Deviation)
        - Computational efficiency: Vectorized operations
        - High accuracy: Effective across various backdoor attacks

    Args:
        model (nn.Module): The model to be inspected
        valset (Dataset): Validation set for calibration (may contain poisoned samples)
        filter_unstable_layers (bool): Whether to filter unstable BN layers. Default: True
        cv_threshold (float): Coefficient of variation threshold for layer filtering. Default: 0.3
        use_min_value (bool): Use minimum instead of maximum activation. Default: False
        verbose (bool): Print detailed information. Default: False
        seed (int): Random seed. Default: 666
        deterministic (bool): Use deterministic algorithms. Default: False
        device (torch.device): Device to run on. Default: None (auto-detect)
        merge_group_size (int): Number of samples to merge per group. Default: 10
        num_merged_samples (int): Number of merged samples. 0 for auto mode. Default: 0
    """

    def __init__(self, model, valset=None, filter_unstable_layers=True,
                 cv_threshold=0.3, use_min_value=False, verbose=False,
                 seed=666, deterministic=False, device=None,
                 merge_group_size=10, num_merged_samples=0):
        self._set_seed(seed, deterministic)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.model = model
        self.model.to(self.device)
        self.model.eval()

        self.valset = valset
        self.filter_unstable_layers = filter_unstable_layers
        self.cv_threshold = cv_threshold
        self.use_min_value = use_min_value
        self.verbose = verbose

        self.merge_group_size = merge_group_size
        self.num_merged_samples = num_merged_samples

        # Get all BatchNorm layers
        self.bn_layers, self.layer_names = self._get_bn_layers()
        if self.verbose:
            print(f"Found {len(self.bn_layers)} BatchNorm layers")

        # Use all BN layers initially
        self.selected_layer_indices = list(range(len(self.bn_layers)))

        # Calibration parameters
        self.medians = None
        self.mads = None
        self.threshold = None
        self.merged_dataset = None
        self.final_power = None
        self.calibration_scores = None

        # Calibrate if valset is provided
        if valset is not None:
            self._calibrate(valset)

    def _set_seed(self, seed, deterministic):
        """Set random seed for reproducibility."""
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)

        if deterministic:
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    def _get_bn_layers(self):
        """Extract all BatchNorm layers from the model."""
        bn_layers = []
        layer_names = []

        def get_layers_recursive(module, prefix=''):
            for name, child in module.named_children():
                full_name = f"{prefix}.{name}" if prefix else name
                if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    bn_layers.append(child)
                    layer_names.append(full_name)
                elif len(list(child.children())) > 0:
                    get_layers_recursive(child, full_name)

        get_layers_recursive(self.model)
        return bn_layers, layer_names

    def _extract_layer_features(self, data_loader):
        """Extract features from BatchNorm layers."""
        self.model.eval()

        layer_outputs = {i: [] for i in self.selected_layer_indices}
        hooks = []

        total_samples = len(data_loader.dataset)
        use_cpu_mode = total_samples > 5000

        def get_hook(layer_idx):
            def hook(module, input, output):
                if use_cpu_mode:
                    layer_outputs[layer_idx].append(output.detach().cpu())
                else:
                    layer_outputs[layer_idx].append(output.detach())
            return hook

        for i in self.selected_layer_indices:
            hook = self.bn_layers[i].register_forward_hook(get_hook(i))
            hooks.append(hook)

        with torch.no_grad():
            for inputs, _ in data_loader:
                inputs = inputs.to(self.device)
                _ = self.model(inputs)

        for hook in hooks:
            hook.remove()

        for layer_idx in list(layer_outputs.keys()):
            if len(layer_outputs[layer_idx]) > 0:
                layer_outputs[layer_idx] = torch.cat(layer_outputs[layer_idx], dim=0)
            else:
                del layer_outputs[layer_idx]

        return layer_outputs

    def _compute_max_activations(self, layer_outputs, power=None, layer_indices=None):
        """Compute maximum/minimum activations for each sample in each layer."""
        max_activations = {}

        if power is None:
            power = self.final_power if hasattr(self, 'final_power') and self.final_power is not None else 1

        if layer_indices is None:
            layer_indices = self.selected_layer_indices

        for layer_idx in layer_indices:
            if layer_idx not in layer_outputs:
                continue
            features = layer_outputs[layer_idx]

            if len(features.shape) == 4:  # [N, C, H, W]
                features_flat = features.view(features.size(0), features.size(1), -1)
                if self.use_min_value:
                    channel_extreme = features_flat.min(dim=2)[0]
                    extreme_acts = channel_extreme.min(dim=1)[0]
                else:
                    channel_extreme = features_flat.max(dim=2)[0]
                    extreme_acts = channel_extreme.max(dim=1)[0]
            elif len(features.shape) == 2:  # [N, D]
                extreme_acts = features.min(dim=1)[0] if self.use_min_value else features.max(dim=1)[0]
            else:
                features_flat = features.view(features.size(0), -1)
                extreme_acts = features_flat.min(dim=1)[0] if self.use_min_value else features_flat.max(dim=1)[0]

            extreme_acts_powered = extreme_acts ** power
            max_activations[layer_idx] = extreme_acts_powered

        return max_activations

    def _create_merged_dataset(self, dataset):
        """Create calibration dataset by merging samples."""
        from torch.utils.data import TensorDataset

        total_samples = len(dataset)

        if self.num_merged_samples == 0:
            actual_num_merged = total_samples // self.merge_group_size
            allow_repeat = False
        else:
            actual_num_merged = self.num_merged_samples
            allow_repeat = True

        if self.verbose:
            print(f"Creating merged calibration dataset: {actual_num_merged} samples")

        merged_images = []
        merged_labels = []

        if not allow_repeat:
            indices = list(range(total_samples))
            random.shuffle(indices)

            for group_idx in range(actual_num_merged):
                start_idx = group_idx * self.merge_group_size
                end_idx = start_idx + self.merge_group_size
                group_indices = indices[start_idx:end_idx]

                group_images = [dataset[idx][0] for idx in group_indices]
                group_labels = [dataset[idx][1] for idx in group_indices]

                stacked_images = torch.stack(group_images)
                merged_image = torch.mean(stacked_images, dim=0)
                merged_label = group_labels[0]

                merged_images.append(merged_image)
                merged_labels.append(merged_label)
        else:
            for group_idx in range(actual_num_merged):
                group_indices = random.choices(range(total_samples), k=self.merge_group_size)

                group_images = [dataset[idx][0] for idx in group_indices]
                group_labels = [dataset[idx][1] for idx in group_indices]

                stacked_images = torch.stack(group_images)
                merged_image = torch.mean(stacked_images, dim=0)
                merged_label = group_labels[0]

                merged_images.append(merged_image)
                merged_labels.append(merged_label)

        merged_images_tensor = torch.stack(merged_images)
        merged_labels_tensor = torch.tensor(merged_labels)
        merged_dataset = TensorDataset(merged_images_tensor, merged_labels_tensor)

        return merged_dataset

    def _filter_stable_layers(self, max_activations):
        """Filter stable BatchNorm layers based on robust coefficient of variation."""
        layer_stats = []

        for bn_idx in self.selected_layer_indices:
            if bn_idx not in max_activations:
                continue
            acts = max_activations[bn_idx]

            if isinstance(acts, torch.Tensor):
                acts = acts.cpu().numpy()

            median_val = np.median(acts)
            mad_val = np.median(np.abs(acts - median_val))
            rcv = mad_val / median_val if median_val > 0 else float('inf')

            layer_stats.append({
                'idx': bn_idx,
                'name': self.layer_names[bn_idx],
                'median': median_val,
                'mad': mad_val,
                'rcv': rcv,
                'keep': rcv <= self.cv_threshold
            })

        filtered_indices = [stat['idx'] for stat in layer_stats if stat['keep']]

        if len(filtered_indices) == 0:
            if self.verbose:
                print("Warning: All BN layers filtered out!")
            return []

        if self.verbose:
            kept_count = len(filtered_indices)
            filtered_count = len(layer_stats) - kept_count
            print(f"Layer filtering: kept {kept_count}, filtered {filtered_count}")

        return filtered_indices

    def _calibrate(self, valset):
        """Calibrate the detector using validation set."""
        if self.verbose:
            print("Starting calibration...")

        # Create merged dataset
        merged_valset = self._create_merged_dataset(valset)
        self.merged_dataset = merged_valset

        # Step 1: Compute median and MAD using all samples
        original_loader = torch.utils.data.DataLoader(valset, batch_size=128, shuffle=False)
        original_layer_outputs = self._extract_layer_features(original_loader)
        original_max_activations = self._compute_max_activations(original_layer_outputs, power=1)

        # Filter stable layers
        if self.filter_unstable_layers:
            filtered_indices = self._filter_stable_layers(original_max_activations)
            self.selected_layer_indices = filtered_indices

        # Compute median and MAD
        self.medians = {}
        self.mads = {}

        for layer_idx in self.selected_layer_indices:
            acts = original_max_activations[layer_idx]
            if isinstance(acts, torch.Tensor):
                acts = acts.cpu().numpy()
            median = np.median(acts)
            mad = np.median(np.abs(acts - median))

            self.medians[layer_idx] = median
            self.mads[layer_idx] = mad

        # Step 2: Compute threshold using merged samples
        merged_loader = torch.utils.data.DataLoader(merged_valset, batch_size=128, shuffle=False)
        merged_layer_outputs = self._extract_layer_features(merged_loader)
        merged_max_activations = self._compute_max_activations(merged_layer_outputs, power=1)

        # Compute modified z-scores
        deviation_matrix = []
        for layer_idx in self.selected_layer_indices:
            max_acts = merged_max_activations[layer_idx]
            if isinstance(max_acts, torch.Tensor):
                max_acts = max_acts.cpu().numpy()

            median = self.medians[layer_idx]
            mad = self.mads[layer_idx]

            if mad > 0:
                z_modified = 0.6745 * (max_acts - median) / mad
            else:
                z_modified = np.zeros_like(max_acts)

            deviation_scores = np.abs(z_modified)
            deviation_matrix.append(deviation_scores)

        deviation_matrix = np.array(deviation_matrix).T
        K = len(self.selected_layer_indices)
        clean_scores = np.linalg.norm(deviation_matrix, axis=1) / np.sqrt(K)

        self.calibration_scores = clean_scores.copy()

        # Compute original sample scores for adaptive power selection
        original_deviation_matrix = []
        for layer_idx in self.selected_layer_indices:
            max_acts = original_max_activations[layer_idx]
            if isinstance(max_acts, torch.Tensor):
                max_acts = max_acts.cpu().numpy()

            median = self.medians[layer_idx]
            mad = self.mads[layer_idx]

            if mad > 0:
                z_modified = 0.6745 * (max_acts - median) / mad
            else:
                z_modified = np.zeros_like(max_acts)

            deviation_scores = np.abs(z_modified)
            original_deviation_matrix.append(deviation_scores)

        original_deviation_matrix = np.array(original_deviation_matrix).T
        original_scores = np.linalg.norm(original_deviation_matrix, axis=1) / np.sqrt(K)

        # Adaptive power selection
        current_power = 1
        selected_threshold = None
        last_valid_power = None

        # Save power-1 state
        power1_selected_indices = self.selected_layer_indices.copy()
        power1_medians = self.medians.copy()
        power1_mads = self.mads.copy()
        power1_clean_scores = clean_scores.copy()

        while current_power <= 5:
            valset_scores_mean = np.mean(original_scores)
            valset_scores_median = np.median(original_scores)
            valset_scores_mad = np.median(np.abs(original_scores - valset_scores_median))

            right_side = valset_scores_median + valset_scores_mad
            difference = valset_scores_mean - right_side

            if difference > 0:
                last_valid_power = current_power
                selected_threshold = np.percentile(clean_scores, 95)
                break
            else:
                if current_power == 5:
                    # Revert to power 1
                    current_power = 1
                    self.selected_layer_indices = power1_selected_indices.copy()
                    self.medians = power1_medians.copy()
                    self.mads = power1_mads.copy()
                    clean_scores = power1_clean_scores.copy()
                    self.calibration_scores = clean_scores.copy()
                    selected_threshold = np.percentile(clean_scores, 95)
                    last_valid_power = 1
                    break
                else:
                    current_power += 1
                    self.selected_layer_indices = list(range(len(self.bn_layers)))

                    new_max_activations = self._compute_max_activations(
                        original_layer_outputs,
                        power=current_power,
                        layer_indices=list(range(len(self.bn_layers)))
                    )

                    if self.filter_unstable_layers:
                        filtered_indices = self._filter_stable_layers(new_max_activations)
                        if len(filtered_indices) == 0:
                            current_power = 1
                            self.selected_layer_indices = power1_selected_indices.copy()
                            self.medians = power1_medians.copy()
                            self.mads = power1_mads.copy()
                            clean_scores = power1_clean_scores.copy()
                            self.calibration_scores = clean_scores.copy()
                            selected_threshold = np.percentile(clean_scores, 95)
                            last_valid_power = 1
                            break
                        self.selected_layer_indices = filtered_indices

                    # Recompute statistics
                    self.medians = {}
                    self.mads = {}
                    for layer_idx in self.selected_layer_indices:
                        acts = new_max_activations[layer_idx]
                        if isinstance(acts, torch.Tensor):
                            acts = acts.cpu().numpy()
                        median = np.median(acts)
                        mad = np.median(np.abs(acts - median))
                        self.medians[layer_idx] = median
                        self.mads[layer_idx] = mad

                    # Recompute scores
                    original_deviation_matrix = []
                    for layer_idx in self.selected_layer_indices:
                        max_acts = new_max_activations[layer_idx]
                        if isinstance(max_acts, torch.Tensor):
                            max_acts = max_acts.cpu().numpy()

                        median = self.medians[layer_idx]
                        mad = self.mads[layer_idx]

                        if mad > 0:
                            z_modified = 0.6745 * (max_acts - median) / mad
                        else:
                            z_modified = np.zeros_like(max_acts)

                        deviation_scores = np.abs(z_modified)
                        original_deviation_matrix.append(deviation_scores)

                    original_deviation_matrix = np.array(original_deviation_matrix).T
                    K = len(self.selected_layer_indices)
                    original_scores = np.linalg.norm(original_deviation_matrix, axis=1) / np.sqrt(K)

                    merged_new_max_activations = self._compute_max_activations(
                        merged_layer_outputs,
                        power=current_power,
                        layer_indices=self.selected_layer_indices
                    )

                    deviation_matrix = []
                    for layer_idx in self.selected_layer_indices:
                        max_acts = merged_new_max_activations[layer_idx]
                        if isinstance(max_acts, torch.Tensor):
                            max_acts = max_acts.cpu().numpy()

                        median = self.medians[layer_idx]
                        mad = self.mads[layer_idx]

                        if mad > 0:
                            z_modified = 0.6745 * (max_acts - median) / mad
                        else:
                            z_modified = np.zeros_like(max_acts)

                        deviation_scores = np.abs(z_modified)
                        deviation_matrix.append(deviation_scores)

                    deviation_matrix = np.array(deviation_matrix).T
                    K = len(self.selected_layer_indices)
                    clean_scores = np.linalg.norm(deviation_matrix, axis=1) / np.sqrt(K)
                    self.calibration_scores = clean_scores.copy()

        self.threshold = selected_threshold
        self.final_power = last_valid_power if last_valid_power is not None else 1

        if self.verbose:
            print(f"Calibration complete. Threshold: {self.threshold:.6f}, Power: {self.final_power}")

    def _compute_scores(self, layer_outputs):
        """Compute anomaly scores for samples."""
        max_activations = self._compute_max_activations(layer_outputs)

        deviation_list = []
        for bn_idx in self.selected_layer_indices:
            max_acts = max_activations[bn_idx]
            median = self.medians[bn_idx]
            mad = self.mads[bn_idx]

            if mad > 0:
                z_modified = 0.6745 * (max_acts - median) / mad
            else:
                if isinstance(max_acts, torch.Tensor):
                    z_modified = torch.zeros_like(max_acts)
                else:
                    z_modified = np.zeros_like(max_acts)

            if isinstance(z_modified, torch.Tensor):
                deviation_scores = torch.abs(z_modified)
            else:
                deviation_scores = np.abs(z_modified)

            deviation_list.append(deviation_scores)

        if isinstance(deviation_list[0], torch.Tensor):
            deviation_matrix = torch.stack(deviation_list, dim=1)
            K = len(self.selected_layer_indices)
            scores = torch.norm(deviation_matrix, dim=1) / np.sqrt(K)
            scores = scores.cpu().numpy()
        else:
            deviation_matrix = np.array(deviation_list).T
            K = len(self.selected_layer_indices)
            scores = np.linalg.norm(deviation_matrix, axis=1) / np.sqrt(K)

        return scores

    def test(self, testset, poisoned_testset):
        """Test FastFD detection performance.

        Args:
            testset: Clean test set
            poisoned_testset: Poisoned test set

        Returns:
            dict: Detection metrics (TPR, FPR, AUC, F1, TP, TN, FP, FN)
        """
        if self.medians is None or self.mads is None:
            raise RuntimeError("Please calibrate first by providing valset")

        benign_loader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False)
        poison_loader = torch.utils.data.DataLoader(poisoned_testset, batch_size=128, shuffle=False)

        benign_layer_outputs = self._extract_layer_features(benign_loader)
        poison_layer_outputs = self._extract_layer_features(poison_loader)

        benign_scores = self._compute_scores(benign_layer_outputs)
        poison_scores = self._compute_scores(poison_layer_outputs)

        y_true = np.concatenate([np.zeros(len(benign_scores)), np.ones(len(poison_scores))])
        y_score = np.concatenate([benign_scores, poison_scores])
        y_pred = y_score > self.threshold

        fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
        auc = metrics.auc(fpr, tpr)
        cm = metrics.confusion_matrix(y_true, y_pred)

        if cm.size == 1:
            if y_pred.sum() == 0:
                tn, fp, fn, tp = cm[0, 0], 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, cm[0, 0]
        else:
            tn, fp, fn, tp = cm.ravel()

        myf1 = metrics.f1_score(y_true, y_pred, zero_division=0)

        tpr_value = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
        fpr_value = fp / (tn + fp) * 100 if (tn + fp) > 0 else 0.0

        if self.verbose:
            print(f"TPR: {tpr_value:.2f}%")
            print(f"FPR: {fpr_value:.2f}%")
            print(f"AUC: {auc:.4f}")
            print(f"F1: {myf1:.4f}")

        return {
            'TPR': tpr_value,
            'FPR': fpr_value,
            'AUC': auc,
            'F1': myf1,
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn)
        }

    def get_scores(self, dataset):
        """Compute anomaly scores for all samples in dataset.

        Args:
            dataset: Dataset to compute scores for

        Returns:
            np.ndarray: Anomaly scores for each sample
        """
        total_samples = len(dataset)

        if total_samples <= 5000:
            data_loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
            layer_outputs = self._extract_layer_features(data_loader)
            return self._compute_scores(layer_outputs)

        # Process in chunks for large datasets
        chunk_size = 5000
        all_scores = []

        for start_idx in range(0, total_samples, chunk_size):
            end_idx = min(start_idx + chunk_size, total_samples)
            indices = list(range(start_idx, end_idx))
            chunk_dataset = torch.utils.data.Subset(dataset, indices)
            chunk_scores = self.get_scores(chunk_dataset)
            all_scores.append(chunk_scores)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return np.concatenate(all_scores)

    def detect(self, dataset):
        """Detect backdoor samples in dataset.

        Args:
            dataset: Dataset to detect

        Returns:
            np.ndarray: Boolean array indicating backdoor samples
        """
        scores = self.get_scores(dataset)
        return scores > self.threshold
