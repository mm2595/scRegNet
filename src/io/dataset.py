"""
Dataset classes for scRegNet
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, Optional, Tuple, Any, Union
import h5py
import pandas as pd
from pathlib import Path
import pickle


class scRegNetDataset(Dataset):
    """
    Dataset for scRegNet training.
    Handles expression data, gene features, and metadata.
    """

    def __init__(
        self,
        expression_data: Union[np.ndarray, torch.Tensor, str],
        gene_features: Union[np.ndarray, torch.Tensor],
        gene_graph: Union[np.ndarray, torch.Tensor],
        metadata: Dict[str, Union[np.ndarray, torch.Tensor]],
        standardize: bool = True,
        compute_cp10k: bool = True,
        compute_log: bool = True,
        cache_processed: bool = True,
        norm_stats: Optional[Dict[str, torch.Tensor]] = None  # Frozen normalization stats
    ):
        """
        Initialize scRegNet dataset.

        Args:
            expression_data: Expression matrix (n_cells, n_genes) or path to file
            gene_features: Gene feature matrix (n_genes, feature_dim)
            gene_graph: Gene graph edge index (2, n_edges)
            metadata: Dictionary with protocol, tissue, species, stimulation IDs
            standardize: Whether to standardize expression
            compute_cp10k: Whether to compute CP10K normalization
            compute_log: Whether to compute log transformation
            cache_processed: Whether to cache processed data
            norm_stats: Pre-computed normalization statistics (mean, std) from training set.
                       If provided, use these frozen stats instead of computing from data.
        """
        # Load expression data
        if isinstance(expression_data, str):
            self.expression = self._load_expression(expression_data)
        else:
            self.expression = self._to_tensor(expression_data)

        self.n_cells, self.n_genes = self.expression.shape

        # Convert to tensors
        self.gene_features = self._to_tensor(gene_features)
        self.gene_graph = self._to_tensor(gene_graph, dtype=torch.long)

        # Process metadata
        self.metadata = {}
        for key, value in metadata.items():
            self.metadata[key] = self._to_tensor(value, dtype=torch.long)

        # Store preprocessing flags
        self.compute_cp10k = compute_cp10k
        self.compute_log = compute_log
        self.standardize = standardize

        # Preprocess expression data
        self.cache_processed = cache_processed
        if cache_processed:
            self.cp10k = None
            self.log_expression = None
            self.standardized_expression = None

            if compute_cp10k:
                self.cp10k = self._compute_cp10k(self.expression)
            else:
                self.cp10k = self.expression

            if compute_log:
                self.log_expression = torch.log1p(self.cp10k)
            else:
                self.log_expression = self.cp10k

            if standardize:
                if norm_stats is not None:
                    self.standardized_expression = self._standardize_with_stats(
                        self.log_expression, norm_stats['mean'], norm_stats['std']
                    )
                    self.norm_mean = norm_stats['mean']
                    self.norm_std = norm_stats['std']
                else:
                    self.standardized_expression, self.norm_mean, self.norm_std = \
                        self._standardize_with_return(self.log_expression)
            else:
                self.standardized_expression = self.log_expression
                self.norm_mean = None
                self.norm_std = None

    def _to_tensor(self, data: Union[np.ndarray, torch.Tensor], dtype=None) -> torch.Tensor:
        """Convert data to tensor."""
        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
        elif isinstance(data, torch.Tensor):
            tensor = data
        else:
            tensor = torch.tensor(data)

        if dtype is not None:
            tensor = tensor.to(dtype)
        else:
            if tensor.dtype not in [torch.float32, torch.float64]:
                tensor = tensor.float()

        return tensor

    def _load_expression(self, path: str) -> torch.Tensor:
        """Load expression data from file."""
        path = Path(path)

        if path.suffix == '.h5':
            with h5py.File(path, 'r') as f:
                expression = f['expression'][:]
        elif path.suffix == '.npy':
            expression = np.load(path)
        elif path.suffix == '.csv':
            expression = pd.read_csv(path, index_col=0).values
        elif path.suffix == '.pkl':
            with open(path, 'rb') as f:
                expression = pickle.load(f)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

        return self._to_tensor(expression)

    def _compute_cp10k(self, expression: torch.Tensor) -> torch.Tensor:
        """Compute CP10K normalization."""
        row_sums = expression.sum(dim=1, keepdim=True)
        row_sums = torch.where(row_sums == 0, torch.ones_like(row_sums), row_sums)
        return (expression / row_sums) * 10000

    def _standardize(self, expression: torch.Tensor) -> torch.Tensor:
        """Standardize expression to zero mean and unit variance (deprecated, use _standardize_with_return)."""
        mean = expression.mean(dim=0, keepdim=True)
        std = expression.std(dim=0, keepdim=True)
        # Clip std to minimum threshold to prevent z-score explosion from low-variance genes
        MIN_STD = 0.01
        std = torch.clamp(std, min=MIN_STD)
        return (expression - mean) / std

    def _standardize_with_return(self, expression: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standardize and return both standardized data and statistics."""
        mean = expression.mean(dim=0, keepdim=True)
        std = expression.std(dim=0, keepdim=True)
        # Clip std to minimum threshold to prevent z-score explosion from low-variance genes
        MIN_STD = 0.01
        std = torch.clamp(std, min=MIN_STD)
        standardized = (expression - mean) / std
        return standardized, mean.squeeze(0), std.squeeze(0)

    def _standardize_with_stats(self, expression: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Standardize using pre-computed (frozen) statistics."""
        return (expression - mean.unsqueeze(0)) / std.unsqueeze(0)

    def get_norm_stats(self) -> Optional[Dict[str, torch.Tensor]]:
        """Get normalization statistics."""
        if self.norm_mean is not None and self.norm_std is not None:
            return {'mean': self.norm_mean, 'std': self.norm_std}
        return None

    def __len__(self) -> int:
        return self.n_cells

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get item by index."""
        item = {
            'expression': self.expression[idx],
            'gene_features': self.gene_features,
            'edge_index': self.gene_graph,
        }

        # Add processed expression
        if self.cache_processed:
            if self.cp10k is not None:
                item['cp10k'] = self.cp10k[idx]
            else:
                item['cp10k'] = self._compute_cp10k(self.expression[idx:idx+1]).squeeze(0)

            if self.log_expression is not None:
                item['log_expression'] = self.log_expression[idx]
            else:
                item['log_expression'] = torch.log1p(item['cp10k'])

            if self.standardized_expression is not None:
                item['standardized_expression'] = self.standardized_expression[idx]
            else:
                item['standardized_expression'] = item['log_expression']
        else:
            expr = self.expression[idx:idx+1]

            if self.compute_cp10k:
                cp10k_single = self._compute_cp10k(expr).squeeze(0)
            else:
                cp10k_single = self.expression[idx]
            item['cp10k'] = cp10k_single

            if self.compute_log:
                log_single = torch.log1p(cp10k_single)
            else:
                log_single = cp10k_single
            item['log_expression'] = log_single

            if self.standardize:
                item['standardized_expression'] = log_single
            else:
                item['standardized_expression'] = log_single

        # Add metadata
        for key, value in self.metadata.items():
            if key in ['protocol_ids', 'tissue_ids', 'species_ids', 'stimulation_ids', 'cell_type_ids']:
                item[key] = value[idx]

        return item

    def get_gene_info(self) -> Dict[str, Any]:
        """Get information about genes."""
        return {
            'n_genes': self.n_genes,
            'gene_features': self.gene_features,
            'gene_graph': self.gene_graph,
            'feature_dim': self.gene_features.shape[1],
            'n_edges': self.gene_graph.shape[1]
        }

    def get_cell_info(self) -> Dict[str, Any]:
        """Get information about cells."""
        info = {'n_cells': self.n_cells}

        for key, value in self.metadata.items():
            if key.endswith('_ids'):
                info[f'n_{key[:-4]}s'] = int(value.max() + 1)

        return info


class EdgeDataset(Dataset):
    """
    Dataset for edge (GRN) training.
    """

    def __init__(
        self,
        edge_indices: Union[np.ndarray, torch.Tensor],
        edge_labels: Union[np.ndarray, torch.Tensor],
        balance_classes: bool = False
    ):
        """
        Initialize edge dataset.

        Args:
            edge_indices: Edge indices (n_edges, 2)
            edge_labels: Edge labels (n_edges,)
            balance_classes: Whether to balance positive/negative samples
        """
        self.edge_indices = self._to_tensor(edge_indices, dtype=torch.long)
        self.edge_labels = self._to_tensor(edge_labels, dtype=torch.float)

        if balance_classes:
            self._balance_classes()

    def _to_tensor(self, data: Union[np.ndarray, torch.Tensor], dtype=None) -> torch.Tensor:
        """Convert data to tensor."""
        if isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
        elif isinstance(data, torch.Tensor):
            tensor = data
        else:
            tensor = torch.tensor(data)

        if dtype is not None:
            tensor = tensor.to(dtype)

        return tensor

    def _balance_classes(self):
        """Balance positive and negative samples."""
        pos_mask = self.edge_labels == 1
        neg_mask = self.edge_labels == 0

        pos_indices = torch.where(pos_mask)[0]
        neg_indices = torch.where(neg_mask)[0]

        n_pos = len(pos_indices)
        n_neg = len(neg_indices)

        if n_pos < n_neg:
            # Undersample negative
            neg_indices = neg_indices[torch.randperm(n_neg)[:n_pos]]
            selected_indices = torch.cat([pos_indices, neg_indices])
        elif n_neg < n_pos:
            # Undersample positive
            pos_indices = pos_indices[torch.randperm(n_pos)[:n_neg]]
            selected_indices = torch.cat([pos_indices, neg_indices])
        else:
            selected_indices = torch.arange(len(self.edge_labels))

        # Shuffle
        selected_indices = selected_indices[torch.randperm(len(selected_indices))]

        self.edge_indices = self.edge_indices[selected_indices]
        self.edge_labels = self.edge_labels[selected_indices]

    def __len__(self) -> int:
        return len(self.edge_labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'edge_indices': self.edge_indices[idx],
            'edge_labels': self.edge_labels[idx]
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        n_positive = (self.edge_labels == 1).sum().item()
        n_negative = (self.edge_labels == 0).sum().item()

        return {
            'n_edges': len(self.edge_labels),
            'n_positive': n_positive,
            'n_negative': n_negative,
            'positive_ratio': n_positive / len(self.edge_labels),
            'n_unique_sources': len(torch.unique(self.edge_indices[:, 0])),
            'n_unique_targets': len(torch.unique(self.edge_indices[:, 1]))
        }


class CombinedDataset(Dataset):
    """
    Combined dataset that returns both cell and edge data.
    """

    def __init__(
        self,
        cell_dataset: scRegNetDataset,
        edge_dataset: EdgeDataset,
        edge_sampling_rate: float = 1.0
    ):
        """
        Initialize combined dataset.

        Args:
            cell_dataset: Cell expression dataset
            edge_dataset: Edge dataset
            edge_sampling_rate: Fraction of edges to sample per epoch
        """
        self.cell_dataset = cell_dataset
        self.edge_dataset = edge_dataset
        self.edge_sampling_rate = edge_sampling_rate

        self.length = len(cell_dataset)
        self.n_edges = len(edge_dataset)
        self.edges_per_sample = max(1, int(self.n_edges * edge_sampling_rate / self.length))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get combined item."""
        # Get cell data
        cell_data = self.cell_dataset[idx]

        # Sample edges
        edge_indices_list = []
        edge_labels_list = []

        for _ in range(self.edges_per_sample):
            edge_idx = torch.randint(0, self.n_edges, (1,)).item()
            edge_data = self.edge_dataset[edge_idx]
            edge_indices_list.append(edge_data['edge_indices'])
            edge_labels_list.append(edge_data['edge_labels'])

        # Stack edges
        if edge_indices_list:
            cell_data['sampled_edge_indices'] = torch.stack(edge_indices_list)
            cell_data['sampled_edge_labels'] = torch.stack(edge_labels_list)

        return cell_data