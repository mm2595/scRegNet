"""
Data loaders for Stage A training.

Provides utilities to load:
- Hybrid gene features (416D) from NPZ
- Shard manifest and normalization stats
- Cell expression data from shards
- Gene graph from STRING or feature-based k-NN
"""

from __future__ import annotations

import json
import h5py
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field


@dataclass
class GeneFeatures:
    """Container for gene feature artifacts."""
    gene_ids: np.ndarray  # (N_genes,) gene identifiers
    features: np.ndarray  # (N_genes, 1568) hybrid features
    channel_slices: Dict[str, Tuple[int, int]]  # Channel boundaries
    masks: Dict[str, np.ndarray]  # Coverage masks per channel
    provenance: Dict[str, Dict]  # Source metadata
    gene_index_mapping: Optional[np.ndarray] = None  # Mapping from original to filtered indices (if filtered)


@dataclass
class ShardManifest:
    """Container for shard manifest data."""
    version: str
    created_at: str
    norm_stats_path: Path
    gene_vocab_path: Path
    splits: List[Dict]  # List of shard entries

    @property
    def train_shards(self) -> List[Dict]:
        """Get all training shards."""
        return [s for s in self.splits if s['split'] == 'train']

    @property
    def val_shards(self) -> List[Dict]:
        """Get all validation shards."""
        return [s for s in self.splits if s['split'] == 'validation']

    @property
    def audit_shards(self) -> List[Dict]:
        """Get all audit shards."""
        return [s for s in self.splits if s['split'] == 'audit']


def load_hybrid_features(
    features_path: Union[str, Path],
    device: Optional[torch.device] = None
) -> GeneFeatures:
    """
    Load hybrid gene features from NPZ file.

    Args:
        features_path: Path to hybrid_gene_features_v1.npz
        device: Optional device to load tensors onto

    Returns:
        GeneFeatures object with all artifacts

    Example:
        >>> gene_feats = load_hybrid_features("/hybrid_gene_features_v1.npz")
        >>> print(gene_feats.features.shape)  # (38563, 416)
        >>> print(gene_feats.channel_slices)  # {'teacher_prior': (0, 128), ...}
    """
    features_path = Path(features_path)

    if not features_path.exists():
        raise FileNotFoundError(f"Hybrid features not found: {features_path}")

    print(f"Loading hybrid gene features from {features_path}...")

    with np.load(features_path, allow_pickle=True) as data:
        gene_ids = data['gene_ids']
        features = data['features'].astype(np.float32)
        channel_slices = data['channel_slices'].item()
        masks = data['masks'].item()
        provenance = data.get('provenance', {})
        if isinstance(provenance, np.ndarray):
            provenance = provenance.item()

    # Handle NaN values (impute with 0)
    nan_count = np.isnan(features).sum()
    if nan_count > 0:
        print(f"Found {nan_count:,} NaN values ({100 * nan_count / features.size:.2f}%), replacing with 0")
        features = np.nan_to_num(features, nan=0.0)

    print(f"Loaded {len(gene_ids):,} genes with {features.shape[1]}D features")
    print(f"Channels: {list(channel_slices.keys())}")

    return GeneFeatures(
        gene_ids=gene_ids,
        features=features,
        channel_slices=channel_slices,
        masks=masks,
        provenance=provenance,
        gene_index_mapping=None
    )


def filter_gene_features(
    gene_features: GeneFeatures,
    min_channels: int = 3
) -> Tuple[GeneFeatures, np.ndarray]:
    """
    Filter genes based on coverage across BIOLOGICAL channels only.

    Removes genes with data in fewer than min_channels
    Only counts first 3 channels
    (teacher_prior, regulation_channel, network_ontology), NOT expression_statistics.

    Args:
        gene_features: GeneFeatures object to filter
        min_channels: Minimum number of BIOLOGICAL channels required (default: 3)

    Returns:
        filtered_features: New GeneFeatures object with filtered genes
        gene_index_mapping: Array mapping original indices to filtered indices
                           -1 for removed genes

    Example:
        >>> filtered_feats, mapping = filter_gene_features(gene_feats, min_channels=2)
        >>> print(f"Kept {len(filtered_feats.gene_ids)} / {len(gene_feats.gene_ids)} genes")
    """
    n_genes_original = len(gene_features.gene_ids)

    biological_channels = ['teacher_prior', 'regulation_channel', 'network_ontology']
    channels_with_data = np.zeros(n_genes_original, dtype=int)

    for channel_name, mask in gene_features.masks.items():
        if channel_name in biological_channels:  
            if mask is not None and hasattr(mask, '__len__'):
                channels_with_data += mask.astype(int)

    keep_mask = channels_with_data >= min_channels
    n_genes_kept = np.sum(keep_mask)
    n_genes_removed = n_genes_original - n_genes_kept

    print(f"  Original genes: {n_genes_original:,}")
    print(f"  Kept genes: {n_genes_kept:,} ({n_genes_kept/n_genes_original*100:.2f}%)")
    print(f"  Removed genes: {n_genes_removed:,} ({n_genes_removed/n_genes_original*100:.2f}%)")

    print(f"\n  Gene distribution by BIOLOGICAL channel count (teacher/regulation/network):")
    for i in range(4):
        count = np.sum(channels_with_data == i)
        status = "REMOVED" if i < min_channels else "KEPT"
        print(f"    {i} bio channels: {count:6,} genes ({count/n_genes_original*100:5.2f}%) - {status}")

    gene_index_mapping = np.full(n_genes_original, -1, dtype=np.int64)
    gene_index_mapping[keep_mask] = np.arange(n_genes_kept)

    filtered_gene_ids = gene_features.gene_ids[keep_mask]

    filtered_features = gene_features.features[keep_mask, :]

    filtered_masks = {}
    for channel_name, mask in gene_features.masks.items():
        if mask is not None and hasattr(mask, '__len__'):
            filtered_masks[channel_name] = mask[keep_mask]
        else:
            filtered_masks[channel_name] = mask

    filtered_provenance = gene_features.provenance.copy() if gene_features.provenance else {}
    filtered_provenance['filtering'] = {
        'min_channels': min_channels,
        'genes_kept': int(n_genes_kept),
        'genes_removed': int(n_genes_removed),
        'retention_rate': float(n_genes_kept / n_genes_original)
    }

    filtered_gene_features = GeneFeatures(
        gene_ids=filtered_gene_ids,
        features=filtered_features,
        channel_slices=gene_features.channel_slices,  # Channel boundaries unchanged
        masks=filtered_masks,
        provenance=filtered_provenance,
        gene_index_mapping=gene_index_mapping
    )

    return filtered_gene_features, gene_index_mapping


def load_shard_manifest(
    manifest_path: Union[str, Path]
) -> ShardManifest:
    """
    Load shard manifest JSON.

    Args:
        manifest_path: Path to stageA_manifest.json

    Returns:
        ShardManifest object

    Example:
        >>> manifest = load_shard_manifest("/scratch/.../stageA_manifest.json")
        >>> print(len(manifest.train_shards))  # Number of training shards
        >>> print(manifest.norm_stats_path)  # Path to norm_stats.json
    """
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, 'r') as f:
        data = json.load(f)

    base_dir = manifest_path.parent
    norm_stats_path = base_dir / data['norm_stats']
    gene_vocab_path = base_dir / data['gene_vocab']

    manifest = ShardManifest(
        version=data['version'],
        created_at=data['created_at'],
        norm_stats_path=norm_stats_path,
        gene_vocab_path=gene_vocab_path,
        splits=data['splits']
    )

    print(f"Loaded manifest (version {manifest.version})")
    print(f"  Train shards: {len(manifest.train_shards)}")
    print(f"  Val shards: {len(manifest.val_shards)}")
    print(f"  Audit shards: {len(manifest.audit_shards)}")

    return manifest


def load_norm_stats(
    norm_stats_path: Union[str, Path]
) -> Dict[str, torch.Tensor]:
    """
    Load normalization statistics (mean/std) from JSON.

    Args:
        norm_stats_path: Path to norm_stats.json

    Returns:
        Dictionary with 'mean' and 'std' tensors (38563,)

    Example:
        >>> stats = load_norm_stats("/scratch/.../norm_stats.json")
        >>> print(stats['mean'].shape)  # torch.Size([38563])
    """
    norm_stats_path = Path(norm_stats_path)

    if not norm_stats_path.exists():
        raise FileNotFoundError(f"Norm stats not found: {norm_stats_path}")

    with open(norm_stats_path, 'r') as f:
        data = json.load(f)

    return {
        'mean': torch.tensor(data['mean'], dtype=torch.float32),
        'std': torch.tensor(data['std'], dtype=torch.float32)
    }


def filter_norm_stats(
    norm_stats: Dict[str, torch.Tensor],
    gene_index_mapping: np.ndarray
) -> Dict[str, torch.Tensor]:
    """
    Filter normalization statistics to match filtered genes.

    Args:
        norm_stats: Original normalization statistics
        gene_index_mapping: Mapping from original to filtered indices

    Returns:
        Filtered normalization statistics

    Example:
        >>> filtered_stats = filter_norm_stats(norm_stats, gene_index_mapping)
        >>> print(filtered_stats['mean'].shape)  # Smaller size
    """
    keep_mask = gene_index_mapping >= 0

    filtered_stats = {
        'mean': norm_stats['mean'][keep_mask],
        'std': norm_stats['std'][keep_mask]
    }

    n_original = len(norm_stats['mean'])
    n_filtered = len(filtered_stats['mean'])

    print(f"\nFiltered normalization statistics:")
    print(f"  Original: {n_original:,} genes")
    print(f"  Filtered: {n_filtered:,} genes")

    return filtered_stats


def remap_gene_graph(
    edge_index: torch.Tensor,
    gene_index_mapping: np.ndarray
) -> torch.Tensor:
    """
    Remap gene graph edges to filtered gene indices.

    Removes edges where either endpoint gene was filtered out.

    Args:
        edge_index: Original (2, n_edges) edge tensor
        gene_index_mapping: Mapping from original to filtered indices (-1 for removed)

    Returns:
        Remapped edge_index with filtered genes

    Example:
        >>> new_edges = remap_gene_graph(edge_index, gene_index_mapping)
        >>> print(f"Edges: {edge_index.shape[1]} -> {new_edges.shape[1]}")
    """
    n_edges_original = edge_index.shape[1]

    edges = edge_index.cpu().numpy()
    new_src = gene_index_mapping[edges[0]]
    new_dst = gene_index_mapping[edges[1]]
    valid_edges = (new_src >= 0) & (new_dst >= 0)
    new_edges = np.stack([new_src[valid_edges], new_dst[valid_edges]], axis=0)
    remapped_edge_index = torch.tensor(new_edges, dtype=torch.long)

    n_edges_filtered = remapped_edge_index.shape[1]

    print(f"\nRemapped gene graph:")
    print(f"  Original edges: {n_edges_original:,}")
    print(f"  Filtered edges: {n_edges_filtered:,} ({n_edges_filtered/n_edges_original*100:.2f}%)")
    print(f"  Removed edges: {n_edges_original - n_edges_filtered:,}")

    return remapped_edge_index


def load_shard(
    shard_entry: Dict,
    norm_stats: Dict[str, torch.Tensor],
    cache_in_memory: bool = True,
    gene_index_mapping: Optional[np.ndarray] = None
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Load a single shard (expression + metadata).

    Args:
        shard_entry: Shard entry from manifest
        norm_stats: Normalization statistics from load_norm_stats()
        cache_in_memory: If True, load entire shard into memory
        gene_index_mapping: Optional mapping to filter genes (from filter_gene_features)

    Returns:
        standardized_expression: (N_cells, N_genes) float32 tensor (z-scored log1p(cp10k))
        metadata: Dictionary of metadata tensors (protocol_ids, tissue_ids, etc.)

    Example:
        >>> expr, meta = load_shard(manifest.train_shards[0], norm_stats)
        >>> print(expr.shape)  # (n_cells, 38563) or (n_cells, filtered_size)
        >>> print(meta.keys())  # dict_keys(['protocol_ids', 'tissue_ids', ...])
    """
    shard_path = Path(shard_entry['shard'])
    metadata_path = Path(shard_entry['metadata'])

    with h5py.File(shard_path, 'r') as f:
        expression_data = f['expression'][:]
        if isinstance(norm_stats['mean'], torch.Tensor):
            norm_mean = norm_stats['mean'].cpu().numpy()
            norm_std = norm_stats['std'].cpu().numpy()
        else:
            norm_mean = np.array(norm_stats['mean'], dtype=np.float32)
            norm_std = np.array(norm_stats['std'], dtype=np.float32)
        if gene_index_mapping is not None:
            keep_mask = gene_index_mapping >= 0
            norm_mean = norm_mean[keep_mask]
            norm_std = norm_std[keep_mask]
            expression_data = expression_data[:, keep_mask]
        row_sums = expression_data.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0  
        cp10k = expression_data / row_sums * 10000.0
        log1p_expr = np.log1p(cp10k)
        MIN_STD = 0.01  
        norm_std_safe = np.maximum(norm_std, MIN_STD)

        standardized = (log1p_expr - norm_mean) / norm_std_safe

        standardized_expression = torch.tensor(
            standardized,
            dtype=torch.float32
        )

    with np.load(metadata_path, allow_pickle=True) as data:
        metadata = {
            'protocol_ids': torch.tensor(data['protocol_ids'], dtype=torch.long),
            'tissue_ids': torch.tensor(data['tissue_ids'], dtype=torch.long),
            'species_ids': torch.tensor(data['species_ids'], dtype=torch.long)
        }
        if 'cell_type_ids' in data:
            metadata['cell_type_ids'] = torch.tensor(data['cell_type_ids'], dtype=torch.long)

    return standardized_expression, metadata


def load_string_graph(
    string_path: Union[str, Path],
    gene_ids: Optional[np.ndarray] = None
) -> torch.Tensor:
    """
    Load STRING adjacency matrix.

    Args:
        string_path: Path to string_graph_adj.pt 
        gene_ids: Optional gene IDs for validation

    Returns:
        edge_index: (2, n_edges) tensor of gene-gene edges

    Example:
        >>> edge_index = load_string_graph("string_graph_adj.pt")
        >>> print(edge_index.shape)  # (2, ~3.5M) edges
    """
    string_path = Path(string_path)

    if not string_path.exists():
        raise FileNotFoundError(f"STRING graph not found: {string_path}")

    print(f"Loading STRING graph from {string_path}...")
    data = torch.load(string_path)

    edge_index = data['edge_index']
    n_genes = data['n_genes']
    confidence_threshold = data.get('confidence_threshold', 'unknown')
    stats = data.get('stats', {})

    print(f"Loaded {edge_index.shape[1]:,} edges")
    print(f"Covers {n_genes:,} genes")
    print(f"Confidence threshold: {confidence_threshold}")

    if gene_ids is not None and len(gene_ids) != n_genes:
        print(f"Warning: Graph has {n_genes} genes but vocabulary has {len(gene_ids)}")

    return edge_index


def create_stageA_dataset(
    manifest: ShardManifest,
    gene_features: GeneFeatures,
    gene_graph: torch.Tensor,
    split: str = 'train',
    cache_shards: bool = False,
    gene_index_mapping: Optional[np.ndarray] = None
) -> torch.utils.data.Dataset:
    """
    Create a PyTorch dataset for training.

    Args:
        manifest: Shard manifest
        gene_features: Gene feature artifacts
        gene_graph: Gene graph edge_index
        split: 'train', 'validation', or 'audit'
        cache_shards: If True, load all shards into memory
        gene_index_mapping: Optional mapping to filter genes

    Returns:
        PyTorch Dataset combining all shards for the split

    Example:
        >>> dataset = create_stageA_dataset(manifest, gene_feats, edge_index, split='train')
        >>> print(len(dataset))  # Total training cells
        >>> batch = dataset[0]
        >>> print(batch.keys())  # dict_keys(['standardized_expression', 'gene_features', ...])
    """
    from torch.utils.data import Dataset, ConcatDataset

    norm_stats = load_norm_stats(manifest.norm_stats_path)
    if split == 'train':
        shards = manifest.train_shards
    elif split == 'validation' or split == 'val':
        shards = manifest.val_shards
    elif split == 'audit':
        shards = manifest.audit_shards
    else:
        raise ValueError(f"Unknown split: {split}")

    print(f"\nCreating {split} dataset from {len(shards)} shards...")
    shard_datasets = []
    total_cells = 0

    for shard_entry in shards:
        expr, metadata = load_shard(shard_entry, norm_stats, cache_in_memory=cache_shards,
                                    gene_index_mapping=gene_index_mapping)

        class ShardDataset(Dataset):
            def __init__(self, expr, metadata, gene_features, gene_graph):
                self.expr = expr
                self.metadata = metadata
                self.gene_features = torch.tensor(gene_features, dtype=torch.float32)
                self.gene_graph = gene_graph
                self.n_cells = len(expr)

            def __len__(self):
                return self.n_cells

            def __getitem__(self, idx):
                item = {
                    'standardized_expression': self.expr[idx],
                    'gene_features': self.gene_features,
                    'edge_index': self.gene_graph,
                    'protocol_ids': self.metadata['protocol_ids'][idx],
                    'tissue_ids': self.metadata['tissue_ids'][idx],
                    'species_ids': self.metadata['species_ids'][idx]
                }

                if 'cell_type_ids' in self.metadata:
                    item['cell_type_ids'] = self.metadata['cell_type_ids'][idx]

                return item

        dataset = ShardDataset(expr, metadata, gene_features.features, gene_graph)
        shard_datasets.append(dataset)
        total_cells += len(dataset)

        print(f"  Loaded {shard_entry['dataset']} {split}: {len(dataset):,} cells")

    combined_dataset = ConcatDataset(shard_datasets)
    print(f"Total {split} cells: {total_cells:,}")

    return combined_dataset
