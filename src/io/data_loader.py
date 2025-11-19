"""
DataLoader utilities for scRegNet
"""

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from typing import Dict, Optional, Tuple, List
import numpy as np
from .dataset import scRegNetDataset, EdgeDataset, CombinedDataset


def custom_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Handles gene features and edge index that are the same for all samples.
    """
    collated = {}
    stack_keys = [
        'expression', 'cp10k', 'log_expression', 'standardized_expression',
        'protocol_ids', 'tissue_ids', 'species_ids', 'stimulation_ids', 'cell_type_ids'
    ]

    for key in stack_keys:
        if key in batch[0]:
            collated[key] = torch.stack([item[key] for item in batch])

    if 'gene_features' in batch[0]:
        collated['gene_features'] = batch[0]['gene_features']
    if 'edge_index' in batch[0]:
        collated['edge_index'] = batch[0]['edge_index']

    if 'sampled_edge_indices' in batch[0]:
        collated['sampled_edge_indices'] = torch.cat(
            [item['sampled_edge_indices'] for item in batch], dim=0
        )
        collated['sampled_edge_labels'] = torch.cat(
            [item['sampled_edge_labels'] for item in batch], dim=0
        )

    return collated


def edge_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for edge datasets.
    """
    return {
        'edge_indices': torch.stack([item['edge_indices'] for item in batch]),
        'edge_labels': torch.stack([item['edge_labels'] for item in batch])
    }


def create_train_val_test_datasets(
    cell_dataset: scRegNetDataset,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42
) -> Tuple[scRegNetDataset, scRegNetDataset, scRegNetDataset]:
    """
    Split dataset into train/val with frozen normalization stats.
    """
    import torch
    from .dataset import scRegNetDataset

    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "Splits must sum to 1"

    n_samples = len(cell_dataset)
    n_train = int(n_samples * train_split)
    n_val = int(n_samples * val_split)
    n_test = n_samples - n_train - n_val

    torch.manual_seed(seed)
    indices = torch.randperm(n_samples)
    train_indices = indices[:n_train].tolist()
    val_indices = indices[n_train:n_train + n_val].tolist()
    test_indices = indices[n_train + n_val:].tolist()

    train_expression = cell_dataset.expression[train_indices]
    train_metadata = {k: v[train_indices] for k, v in cell_dataset.metadata.items()}

    train_dataset = scRegNetDataset(
        expression_data=train_expression,
        gene_features=cell_dataset.gene_features,
        gene_graph=cell_dataset.gene_graph,
        metadata=train_metadata,
        standardize=cell_dataset.standardize,
        compute_cp10k=cell_dataset.compute_cp10k,
        compute_log=cell_dataset.compute_log,
        cache_processed=True,
        norm_stats=None  # Compute stats from training data
    )

    norm_stats = train_dataset.get_norm_stats()

    val_expression = cell_dataset.expression[val_indices]
    val_metadata = {k: v[val_indices] for k, v in cell_dataset.metadata.items()}

    val_dataset = scRegNetDataset(
        expression_data=val_expression,
        gene_features=cell_dataset.gene_features,
        gene_graph=cell_dataset.gene_graph,
        metadata=val_metadata,
        standardize=cell_dataset.standardize,
        compute_cp10k=cell_dataset.compute_cp10k,
        compute_log=cell_dataset.compute_log,
        cache_processed=True,
        norm_stats=norm_stats  
    )

    test_expression = cell_dataset.expression[test_indices]
    test_metadata = {k: v[test_indices] for k, v in cell_dataset.metadata.items()}

    test_dataset = scRegNetDataset(
        expression_data=test_expression,
        gene_features=cell_dataset.gene_features,
        gene_graph=cell_dataset.gene_graph,
        metadata=test_metadata,
        standardize=cell_dataset.standardize,
        compute_cp10k=cell_dataset.compute_cp10k,
        compute_log=cell_dataset.compute_log,
        cache_processed=True,
        norm_stats=norm_stats  
    )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    cell_dataset: scRegNetDataset,
    edge_dataset: Optional[EdgeDataset] = None,
    batch_size: int = 32,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    shuffle_train: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    edge_batch_size: Optional[int] = None,
    balance_edge_sampling: bool = False,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Create train/val dataloaders for scRegNet.

    Args:
        cell_dataset: Cell expression dataset
        edge_dataset: Optional edge dataset
        batch_size: Batch size for cell data
        train_split: Fraction for training
        val_split: Fraction for validation
        test_split: Fraction for testing
        shuffle_train: Whether to shuffle training data
        num_workers: Number of dataloader workers
        pin_memory: Whether to pin memory
        edge_batch_size: Batch size for edges (if None, uses batch_size)
        balance_edge_sampling: Whether to balance edge sampling

    Returns:
        Dictionary of dataloaders
    """
    train_cell_data, val_cell_data, test_cell_data = create_train_val_test_datasets(
        cell_dataset,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        seed=seed
    )

    dataloaders = {
        'train': DataLoader(
            train_cell_data,
            batch_size=batch_size,
            shuffle=shuffle_train,
            collate_fn=custom_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        ),
        'val': DataLoader(
            val_cell_data,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        ),
        'test': DataLoader(
            test_cell_data,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=custom_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    }

    if edge_dataset is not None:
        edge_batch_size = edge_batch_size or batch_size

        n_edges = len(edge_dataset)
        n_train_edges = int(n_edges * train_split)
        n_val_edges = int(n_edges * val_split)

        edge_indices = torch.randperm(n_edges)
        train_edge_indices = edge_indices[:n_train_edges]
        val_edge_indices = edge_indices[n_train_edges:n_train_edges + n_val_edges]
        test_edge_indices = edge_indices[n_train_edges + n_val_edges:]

        train_edge_data = torch.utils.data.Subset(edge_dataset, train_edge_indices)
        val_edge_data = torch.utils.data.Subset(edge_dataset, val_edge_indices)
        test_edge_data = torch.utils.data.Subset(edge_dataset, test_edge_indices)

        if balance_edge_sampling and hasattr(edge_dataset, 'edge_labels'):
            train_labels = edge_dataset.edge_labels[train_edge_indices]

            class_counts = torch.bincount(train_labels.long())
            class_weights = 1.0 / class_counts.float()
            sample_weights = class_weights[train_labels.long()]

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_edge_data),
                replacement=True
            )
            shuffle_train_edges = False
        else:
            sampler = None
            shuffle_train_edges = shuffle_train

        dataloaders['train_edges'] = DataLoader(
            train_edge_data,
            batch_size=edge_batch_size,
            shuffle=shuffle_train_edges if sampler is None else False,
            sampler=sampler,
            collate_fn=edge_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

        dataloaders['val_edges'] = DataLoader(
            val_edge_data,
            batch_size=edge_batch_size,
            shuffle=False,
            collate_fn=edge_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

        dataloaders['test_edges'] = DataLoader(
            test_edge_data,
            batch_size=edge_batch_size,
            shuffle=False,
            collate_fn=edge_collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory
        )

    return dataloaders


class DataLoaderManager:
    """
    Manager class for handling multiple dataloaders in scRegNet training.
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        cell_dataset: Optional[scRegNetDataset] = None,
        edge_dataset: Optional[EdgeDataset] = None
    ):
        """
        Initialize DataLoader manager.

        Args:
            config: Configuration dictionary or scRegNetConfig
            cell_dataset: Cell expression dataset
            edge_dataset: Edge dataset
        """
        self.config = config or {}
        self.cell_dataset = cell_dataset
        self.edge_dataset = edge_dataset
        self.dataloaders = {}

    def create_pretrain_loaders(
        self,
        batch_size: Optional[int] = None,
        **kwargs
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        """
        Create dataloaders for pretraining stage.

        Returns:
            Tuple of (train_loader, val_loader)
        """
        batch_size = batch_size or self.config.get('pretrain', {}).get('batch_size', 64)

        loaders = create_dataloaders(
            self.cell_dataset,
            edge_dataset=None,  # No edges needed for pretraining
            batch_size=batch_size,
            **kwargs
        )

        self.dataloaders['pretrain_train'] = loaders['train']
        self.dataloaders['pretrain_val'] = loaders.get('val')

        return loaders['train'], loaders.get('val')

    def create_finetune_loaders(
        self,
        batch_size: Optional[int] = None,
        edge_batch_size: Optional[int] = None,
        balance_edges: bool = True,
        **kwargs
    ) -> Dict[str, DataLoader]:
        """
        Create dataloaders for finetuning stage.

        Returns:
            Dictionary with train, val, train_edges, val_edges loaders
        """
        batch_size = batch_size or self.config.get('finetune', {}).get('batch_size', 64)

        loaders = create_dataloaders(
            self.cell_dataset,
            edge_dataset=self.edge_dataset,
            batch_size=batch_size,
            edge_batch_size=edge_batch_size,
            balance_edge_sampling=balance_edges,
            **kwargs
        )

        self.dataloaders['finetune_train'] = loaders['train']
        self.dataloaders['finetune_val'] = loaders.get('val')
        self.dataloaders['finetune_train_edges'] = loaders.get('train_edges')
        self.dataloaders['finetune_val_edges'] = loaders.get('val_edges')

        return {
            'train': loaders['train'],
            'val': loaders.get('val'),
            'train_edges': loaders.get('train_edges'),
            'val_edges': loaders.get('val_edges')
        }

    def create_adapt_loaders(
        self,
        new_cell_dataset: scRegNetDataset,
        new_edge_dataset: Optional[EdgeDataset] = None,
        batch_size: Optional[int] = None,
        **kwargs
    ) -> Dict[str, DataLoader]:
        """
        Create dataloaders for adaptation stage.

        Args:
            new_cell_dataset: New domain cell dataset
            new_edge_dataset: Optional new domain edge dataset
            batch_size: Batch size
            **kwargs: Additional arguments for create_dataloaders

        Returns:
            Dictionary with adapt loaders
        """
        batch_size = batch_size or self.config.get('adapt', {}).get('batch_size', 32)

        loaders = create_dataloaders(
            new_cell_dataset,
            edge_dataset=new_edge_dataset,
            batch_size=batch_size,
            train_split=0.8,  # More for training in adaptation
            val_split=0.2,
            test_split=0.0,
            **kwargs
        )

        self.dataloaders['adapt_train'] = loaders['train']
        self.dataloaders['adapt_val'] = loaders.get('val')

        if new_edge_dataset is not None:
            self.dataloaders['adapt_edges'] = loaders.get('train_edges')

        return {
            'train': loaders['train'],
            'val': loaders.get('val'),
            'edges': loaders.get('train_edges')
        }

    def get_loader(self, name: str) -> Optional[DataLoader]:
        """Get specific dataloader by name."""
        return self.dataloaders.get(name)

    def get_all_loaders(self) -> Dict[str, DataLoader]:
        """Get all created dataloaders."""
        return self.dataloaders

    def print_summary(self):
        """Print summary of all dataloaders."""
        print("DataLoader Summary:")
        print("-" * 40)

        for name, loader in self.dataloaders.items():
            if loader is not None:
                print(f"{name}:")
                print(f"  Batches: {len(loader)}")
                print(f"  Batch size: {loader.batch_size}")

                # Get first batch to show shapes
                for batch in loader:
                    if 'cp10k' in batch:
                        print(f"  Cell data shape: {batch['cp10k'].shape}")
                    if 'edge_indices' in batch:
                        print(f"  Edge data shape: {batch['edge_indices'].shape}")
                    break

        print("-" * 40)