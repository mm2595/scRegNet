"""
Gene vocabulary mapping utilities.

Stage A defines a canonical gene vocabulary.
Stage B/C map their expression data into this vocabulary.
"""

import torch
import numpy as np
from typing import List, Tuple, Dict, Union, Optional
import warnings


def map_expression_to_vocabulary(
    expression: Union[np.ndarray, torch.Tensor],
    source_gene_names: List[str],
    vocab_gene_names: List[str],
    fill_value: float = 0.0,
    return_mask: bool = False,
    warn_missing: bool = True
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Map expression matrix from source gene set to canonical vocabulary.

    Args:
        expression: Expression matrix (n_cells, n_source_genes)
        source_gene_names: Gene names in source data
        vocab_gene_names: Canonical gene names from Stage A
        fill_value: Value for unobserved genes (default 0.0)
        return_mask: If True, return availability mask
        warn_missing: If True, warn about genes in source but not in vocab

    Returns:
        mapped_expression: (n_cells, n_vocab_genes)
        availability_mask: (n_vocab_genes,) if return_mask=True
           1=gene observed in source, 0=gene not observed
    """
    if isinstance(expression, np.ndarray):
        expression = torch.from_numpy(expression).float()

    n_cells = expression.shape[0]
    n_vocab_genes = len(vocab_gene_names)

    vocab_to_idx = {gene: idx for idx, gene in enumerate(vocab_gene_names)}
    source_to_idx = {gene: idx for idx, gene in enumerate(source_gene_names)}
    mapped_expression = torch.full(
        (n_cells, n_vocab_genes),
        fill_value,
        dtype=expression.dtype,
        device=expression.device
    )

    availability_mask = torch.zeros(n_vocab_genes, dtype=torch.bool)

    genes_mapped = []
    genes_not_in_vocab = []

    for source_gene, source_idx in source_to_idx.items():
        if source_gene in vocab_to_idx:
            vocab_idx = vocab_to_idx[source_gene]
            mapped_expression[:, vocab_idx] = expression[:, source_idx]
            availability_mask[vocab_idx] = True
            genes_mapped.append(source_gene)
        else:
            genes_not_in_vocab.append(source_gene)

    n_overlap = len(genes_mapped)
    n_source = len(source_gene_names)
    n_vocab = len(vocab_gene_names)
    n_unobserved = n_vocab - n_overlap

    print(f"Gene vocabulary mapping:")
    print(f"  Source genes: {n_source}")
    print(f"  Vocabulary genes: {n_vocab}")
    print(f"  Mapped (overlap): {n_overlap} ({100*n_overlap/n_source:.1f}% of source)")
    print(f"  Unobserved in source: {n_unobserved} ({100*n_unobserved/n_vocab:.1f}% of vocab)")
    print(f"  Not in vocabulary: {len(genes_not_in_vocab)}")

    if warn_missing and genes_not_in_vocab:
        warnings.warn(
            f"{len(genes_not_in_vocab)} genes in source data are not in vocabulary "
            f"Examples: {genes_not_in_vocab[:5]}"
        )

    if return_mask:
        return mapped_expression, availability_mask
    return mapped_expression


def get_gene_overlap_stats(
    source_gene_names: List[str],
    vocab_gene_names: List[str]
) -> Dict[str, Union[int, float, List[str]]]:
    """
    Get statistics about gene overlap between source and vocabulary.

    Args:
        source_gene_names: Gene names in source dataset
        vocab_gene_names: Canonical vocabulary gene names

    Returns:
        Dictionary with overlap statistics
    """
    source_set = set(source_gene_names)
    vocab_set = set(vocab_gene_names)

    overlap = source_set & vocab_set
    source_only = source_set - vocab_set
    vocab_only = vocab_set - source_set

    stats = {
        'n_overlap': len(overlap),
        'n_source_total': len(source_set),
        'n_vocab_total': len(vocab_set),
        'overlap_frac_source': len(overlap) / len(source_set) if source_set else 0,
        'overlap_frac_vocab': len(overlap) / len(vocab_set) if vocab_set else 0,
        'n_source_only': len(source_only),
        'n_vocab_only': len(vocab_only),
        'source_only_examples': sorted(list(source_only))[:10],
        'vocab_only_examples': sorted(list(vocab_only))[:10]
    }

    return stats


def validate_gene_order(
    gene_names_1: List[str],
    gene_names_2: List[str],
    name_1: str = "dataset1",
    name_2: str = "dataset2"
) -> bool:
    """
    Validate that two gene lists have identical order.

    Args:
        gene_names_1: First gene list
        gene_names_2: Second gene list
        name_1: Name for first dataset (for error messages)
        name_2: Name for second dataset (for error messages)

    Returns:
        True if identical, raises ValueError otherwise
    """
    if len(gene_names_1) != len(gene_names_2):
        raise ValueError(
            f"Gene lists have different lengths: "
            f"{name_1}={len(gene_names_1)}, {name_2}={len(gene_names_2)}"
        )

    mismatches = []
    for i, (g1, g2) in enumerate(zip(gene_names_1, gene_names_2)):
        if g1 != g2:
            mismatches.append((i, g1, g2))

    if mismatches:
        examples = mismatches[:5]
        raise ValueError(
            f"Gene order mismatch between {name_1} and {name_2}. "
            f"Found {len(mismatches)} mismatches. Examples: {examples}"
        )

    return True


def create_availability_mask_from_expression(
    expression: torch.Tensor,
    threshold: float = 0.0
) -> torch.Tensor:
    """
    Create availability mask from expression matrix.

    Marks genes as "available" if they have non-zero expression in at least one cell.

    Args:
        expression: Expression matrix (n_cells, n_genes)
        threshold: Minimum value to consider gene as expressed

    Returns:
        availability_mask: (n_genes,) bool tensor
    """
    return (expression > threshold).any(dim=0)


def print_vocabulary_summary(
    gene_vocabulary: List[str],
    gene_features: Optional[torch.Tensor] = None,
    gene_graph: Optional[torch.Tensor] = None
):
    """
    Print summary of gene vocabulary.

    Args:
        gene_vocabulary: List of gene names
        gene_features: Optional gene features tensor
        gene_graph: Optional gene graph edge index
    """
    print("=" * 60)
    print("Gene Vocabulary Summary")
    print("=" * 60)
    print(f"Number of genes: {len(gene_vocabulary)}")
    print(f"First 10 genes: {gene_vocabulary[:10]}")
    print(f"Last 10 genes: {gene_vocabulary[-10:]}")

    if gene_features is not None:
        print(f"Gene features shape: {tuple(gene_features.shape)}")
        print(f"Feature dimension: {gene_features.shape[1]}")

    if gene_graph is not None:
        print(f"Gene graph edges: {gene_graph.shape[1]}")
        print(f"Graph edge index shape: {tuple(gene_graph.shape)}")

    print("=" * 60)


def save_vocabulary_artifacts(
    save_path: str,
    gene_vocabulary: List[str],
    gene_features: torch.Tensor,
    gene_graph: torch.Tensor,
    norm_stats: Dict[str, torch.Tensor],
    **kwargs
):
    """
    Save gene vocabulary and associated artifacts.

    Args:
        save_path: Path to save checkpoint
        gene_vocabulary: List of gene names in canonical order
        gene_features: Gene feature matrix (n_genes, feature_dim)
        gene_graph: Gene graph edge index (2, n_edges)
        norm_stats: Dict with 'mean' and 'std' tensors
        **kwargs: Additional items to save in checkpoint
    """
    checkpoint = {
        'gene_vocabulary': gene_vocabulary,
        'gene_features': gene_features,
        'gene_graph': gene_graph,
        'norm_stats': norm_stats,
        **kwargs
    }

    torch.save(checkpoint, save_path)
    print(f"Saved vocabulary artifacts to {save_path}")
    print(f"  Genes: {len(gene_vocabulary)}")
    print(f"  Features shape: {tuple(gene_features.shape)}")
    print(f"  Graph edges: {gene_graph.shape[1]}")


def load_vocabulary_artifacts(
    checkpoint_path: str,
    verbose: bool = True
) -> Tuple[List[str], torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """
    Load gene vocabulary artifacts from checkpoint.

    Args:
        checkpoint_path: Path to pretrained checkpoint
        verbose: If True, print loading info

    Returns:
        gene_vocabulary: List of gene names
        gene_features: Gene feature matrix (for reference only, not used in Stage B/C)
        gene_graph: Gene graph edge index (for reference only, not used in Stage B/C)
        norm_stats: Normalization statistics dict
        gene_embeddings: Frozen gene embeddings from Stage A
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    required_keys = ['gene_vocabulary', 'gene_features', 'gene_graph', 'norm_stats', 'gene_embeddings']
    missing_keys = [k for k in required_keys if k not in checkpoint]

    if missing_keys:
        raise KeyError(
            f"Checkpoint is missing required vocabulary artifacts: {missing_keys}. "
            f"This checkpoint may be from an older version that doesn't support "
            f"gene vocabulary mapping or frozen embeddings."
        )

    gene_vocabulary = checkpoint['gene_vocabulary']
    gene_features = checkpoint['gene_features']
    gene_graph = checkpoint['gene_graph']
    norm_stats = checkpoint['norm_stats']
    gene_embeddings = checkpoint['gene_embeddings']

    if verbose:
        print(f"Loaded vocabulary artifacts from {checkpoint_path}")
        print(f"  Genes: {len(gene_vocabulary)}")
        print(f"  Frozen gene embeddings shape: {tuple(gene_embeddings.shape)}")
        print(f"  Features shape: {tuple(gene_features.shape)} (reference only)")
        print(f"  Graph edges: {gene_graph.shape[1]} (reference only)")

    return gene_vocabulary, gene_features, gene_graph, norm_stats, gene_embeddings


