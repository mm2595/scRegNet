"""
Evaluation metrics for scRegNet
"""

import torch
import numpy as np
from typing import Dict, Optional, Union, Tuple
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import warnings


def compute_ece(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
    n_bins: int = 10
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    Args:
        probs: Predicted probabilities
        labels: True binary labels
        n_bins: Number of bins for calibration

    Returns:
        ECE score
    """
    # Convert to numpy
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Flatten arrays
    probs = probs.flatten()
    labels = labels.flatten()

    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (probs > bin_lower) & (probs <= bin_upper)

        if in_bin.sum() > 0:
            # Calculate accuracy and confidence in this bin
            bin_accuracy = labels[in_bin].mean()
            bin_confidence = probs[in_bin].mean()
            bin_weight = in_bin.mean()

            # Add to ECE
            ece += bin_weight * abs(bin_accuracy - bin_confidence)

    return ece


def compute_brier_score(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray]
) -> float:
    """
    Compute Brier Score for binary classification.

    Args:
        probs: Predicted probabilities
        labels: True binary labels

    Returns:
        Brier score (lower is better)
    """
    # Convert to numpy
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Flatten and compute
    probs = probs.flatten()
    labels = labels.flatten()

    return np.mean((probs - labels) ** 2)


def compute_auroc(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray]
) -> float:
    """
    Compute Area Under ROC Curve.

    Args:
        probs: Predicted probabilities
        labels: True binary labels

    Returns:
        AUROC score
    """
    # Convert to numpy
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Flatten
    probs = probs.flatten()
    labels = labels.flatten()
    if len(np.unique(labels)) < 2:
        warnings.warn("Only one class present in labels. AUROC is not defined.")
        return 0.5

    try:
        return roc_auc_score(labels, probs)
    except Exception as e:
        warnings.warn(f"Error computing AUROC: {e}")
        return 0.5


def compute_auprc(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray]
) -> float:
    """
    Compute Area Under Precision-Recall Curve.

    Args:
        probs: Predicted probabilities
        labels: True binary labels

    Returns:
        AUPRC score
    """
    # Convert to numpy
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Flatten
    probs = probs.flatten()
    labels = labels.flatten()
    if labels.sum() == 0:
        warnings.warn("No positive labels. AUPRC is not defined.")
        return 0.0

    try:
        return average_precision_score(labels, probs)
    except Exception as e:
        warnings.warn(f"Error computing AUPRC: {e}")
        return 0.0


def compute_reconstruction_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """
    Compute reconstruction metrics.

    Args:
        predictions: Predicted values
        targets: True values
        mask: Optional mask for which values to evaluate

    Returns:
        Dictionary of reconstruction metrics
    """
    if mask is not None:
        predictions = predictions[mask]
        targets = targets[mask]

    # Compute metrics
    mse = torch.nn.functional.mse_loss(predictions, targets).item()
    mae = torch.nn.functional.l1_loss(predictions, targets).item()

    # Pearson correlation
    if predictions.numel() > 1:
        predictions_flat = predictions.flatten()
        targets_flat = targets.flatten()

        # Center the data
        pred_mean = predictions_flat.mean()
        target_mean = targets_flat.mean()
        pred_centered = predictions_flat - pred_mean
        target_centered = targets_flat - target_mean

        # Compute correlation
        numerator = (pred_centered * target_centered).sum()
        denominator = torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())

        if denominator > 0:
            pearson = (numerator / denominator).item()
        else:
            pearson = 0.0
    else:
        pearson = 0.0

    # R-squared
    if targets.numel() > 1:
        ss_res = ((targets - predictions) ** 2).sum()
        ss_tot = ((targets - targets.mean()) ** 2).sum()
        if ss_tot > 0:
            r_squared = 1 - (ss_res / ss_tot).item()
        else:
            r_squared = 0.0
    else:
        r_squared = 0.0

    return {
        'mse': mse,
        'mae': mae,
        'pearson': pearson,
        'r_squared': r_squared
    }


class MetricsCalculator:
    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all stored predictions and labels."""
        self.edge_probs = []
        self.edge_labels = []
        self.recon_preds = []
        self.recon_targets = []

    def update_edge_metrics(
        self,
        probs: torch.Tensor,
        labels: torch.Tensor
    ):
        """Update edge prediction metrics."""
        self.edge_probs.append(probs.detach().cpu())
        self.edge_labels.append(labels.detach().cpu())

    def update_reconstruction_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ):
        """Update reconstruction metrics."""
        self.recon_preds.append(predictions.detach().cpu())
        self.recon_targets.append(targets.detach().cpu())

    def compute_edge_metrics(self) -> Dict[str, float]:
        """Compute all edge prediction metrics."""
        if not self.edge_probs:
            return {}

        # Concatenate all predictions
        all_probs = torch.cat(self.edge_probs).numpy()
        all_labels = torch.cat(self.edge_labels).numpy()

        # Compute metrics
        metrics = {
            'accuracy': ((all_probs > 0.5) == all_labels).mean(),
            'ece': compute_ece(all_probs, all_labels),
            'brier_score': compute_brier_score(all_probs, all_labels),
        }

        # Add AUROC and AUPRC if applicable
        if len(np.unique(all_labels)) > 1:
            metrics['auroc'] = compute_auroc(all_probs, all_labels)
            metrics['auprc'] = compute_auprc(all_probs, all_labels)

        return metrics

    def compute_reconstruction_metrics(self) -> Dict[str, float]:
        """Compute all reconstruction metrics."""
        if not self.recon_preds:
            return {}

        # Concatenate all predictions
        all_preds = torch.cat(self.recon_preds)
        all_targets = torch.cat(self.recon_targets)

        return compute_reconstruction_metrics(all_preds, all_targets)

    def compute_all_metrics(self) -> Dict[str, float]:
        """Compute all available metrics."""
        metrics = {}

        # Edge metrics
        edge_metrics = self.compute_edge_metrics()
        for key, value in edge_metrics.items():
            metrics[f'edge_{key}'] = value

        # Reconstruction metrics
        recon_metrics = self.compute_reconstruction_metrics()
        for key, value in recon_metrics.items():
            metrics[f'recon_{key}'] = value

        return metrics


def compute_grn_metrics(
    predicted_grn: torch.Tensor,
    true_grn: torch.Tensor,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute metrics for GRN prediction.

    Args:
        predicted_grn: Predicted GRN adjacency matrix or probabilities
        true_grn: True GRN adjacency matrix (binary)
        threshold: Threshold for binarizing predictions

    Returns:
        Dictionary of GRN-specific metrics
    """
    # Flatten matrices
    pred_flat = predicted_grn.flatten()
    true_flat = true_grn.flatten()

    # Binarize predictions
    pred_binary = (pred_flat > threshold).float()

    # Basic metrics
    tp = ((pred_binary == 1) & (true_flat == 1)).sum().item()
    fp = ((pred_binary == 1) & (true_flat == 0)).sum().item()
    tn = ((pred_binary == 0) & (true_flat == 0)).sum().item()
    fn = ((pred_binary == 0) & (true_flat == 1)).sum().item()

    # Calculate metrics
    metrics = {}

    # Precision, Recall, F1
    if tp + fp > 0:
        metrics['precision'] = tp / (tp + fp)
    else:
        metrics['precision'] = 0.0

    if tp + fn > 0:
        metrics['recall'] = tp / (tp + fn)
    else:
        metrics['recall'] = 0.0

    if metrics['precision'] + metrics['recall'] > 0:
        metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / \
                        (metrics['precision'] + metrics['recall'])
    else:
        metrics['f1'] = 0.0

    # Specificity
    if tn + fp > 0:
        metrics['specificity'] = tn / (tn + fp)
    else:
        metrics['specificity'] = 0.0
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator > 0:
        metrics['mcc'] = numerator / denominator
    else:
        metrics['mcc'] = 0.0
    if not torch.allclose(predicted_grn, predicted_grn.round()):
        metrics['auroc'] = compute_auroc(pred_flat, true_flat)
        metrics['auprc'] = compute_auprc(pred_flat, true_flat)
        metrics['ece'] = compute_ece(pred_flat, true_flat)

    return metrics


def find_optimal_threshold(
    probs: Union[torch.Tensor, np.ndarray],
    labels: Union[torch.Tensor, np.ndarray],
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Find optimal threshold for binary classification.

    Args:
        probs: Predicted probabilities
        labels: True binary labels
        metric: Metric to optimize ('f1', 'accuracy', 'youden')

    Returns:
        Tuple of (optimal_threshold, best_metric_value)
    """
    # Convert to numpy
    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # Get ROC curve
    fpr, tpr, thresholds = roc_curve(labels, probs)

    if metric == 'youden':
        # Youden's J statistic
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_threshold = thresholds[best_idx]
        best_score = j_scores[best_idx]

    else:
        # Try different thresholds
        best_score = -1
        best_threshold = 0.5

        for threshold in thresholds:
            pred_binary = (probs >= threshold).astype(int)

            if metric == 'f1':
                tp = ((pred_binary == 1) & (labels == 1)).sum()
                fp = ((pred_binary == 1) & (labels == 0)).sum()
                fn = ((pred_binary == 0) & (labels == 1)).sum()

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0

                if precision + recall > 0:
                    score = 2 * (precision * recall) / (precision + recall)
                else:
                    score = 0

            elif metric == 'accuracy':
                score = (pred_binary == labels).mean()

            if score > best_score:
                best_score = score
                best_threshold = threshold

    return best_threshold, best_score