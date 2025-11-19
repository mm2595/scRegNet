#!/usr/bin/env python3
"""
Masked reconstruction pretraining with:
- 1536D hybrid gene features (teacher prior + regulation + network + expression)
- 166,694 GBM cells from 6 datasets
- Filtered to 4,536 genes with ≥2 biological channels (11.76% retention, 88.24% reduction)
- Regulation channel excludes cis-regulatory (sequence-based) features
- Gene-stratified MCAR masking (15%)
- VAE-based gene encoder with KL annealing

Usage:
    python train_stageA.py --config configs/stageA_20251106.yaml
    python train_stageA.py --config configs/stageA_20251106.yaml --epochs 50 --batch_size 128
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np
import logging
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import scRegNetConfig
from src.model.scregnet import scRegNet
from src.train.pretrain import PretrainTrainer
from src.io.stageA_loaders import (
    load_hybrid_features,
    filter_gene_features,
    filter_norm_stats,
    remap_gene_graph,
    load_shard_manifest,
    load_norm_stats,
    create_stageA_dataset,
    build_knn_graph,
    load_string_graph
)


def setup_logging(log_dir: Path, experiment_name: str):
    """Set up logging to file and console."""
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{experiment_name}_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # Running with torchrun
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])

        # Initialize process group
        dist.init_process_group(backend='nccl')

        # Set device for this process
        torch.cuda.set_device(local_rank)

        return rank, world_size, local_rank
    else:
        return 0, 1, 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def collate_fn(batch):
    # Stack cell-specific tensors
    standardized_expression = torch.stack([item['standardized_expression'] for item in batch])
    protocol_ids = torch.stack([item['protocol_ids'] for item in batch])
    tissue_ids = torch.stack([item['tissue_ids'] for item in batch])
    species_ids = torch.stack([item['species_ids'] for item in batch])

    # Gene features and graph are shared 
    gene_features = batch[0]['gene_features']
    edge_index = batch[0]['edge_index']

    collated = {
        'standardized_expression': standardized_expression,
        'gene_features': gene_features,
        'edge_index': edge_index,
        'protocol_ids': protocol_ids,
        'tissue_ids': tissue_ids,
        'species_ids': species_ids
    }
    if 'cell_type_ids' in batch[0]:
        collated['cell_type_ids'] = torch.stack([item['cell_type_ids'] for item in batch])

    return collated


def main():
    # ========== Argument Parsing ==========
    parser = argparse.ArgumentParser(description='Stage A Pretraining for scRegNet')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to configuration YAML file')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override num_epochs from config')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch_size from config')
    parser.add_argument('--lr', type=float, default=None,
                       help='Override learning_rate from config')
    parser.add_argument('--mask_rate', type=float, default=None,
                       help='Override mask_rate from config')
    parser.add_argument('--device', type=str, default=None,
                       help='Override device from config')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--pilot', action='store_true',
                       help='Run pilot training on subset of data')

    args = parser.parse_args()

    # ========== Setup Distributed Training ==========
    rank, world_size, local_rank = setup_distributed()
    is_main_process = (rank == 0)

    if is_main_process:
        print(f"\n{'='*80}")
        print("STAGE A PRETRAINING - scRegNet")
        if world_size > 1:
            print(f"DISTRIBUTED TRAINING: {world_size} GPUs")
        print(f"{'='*80}\n")

    # ========== Load Configuration ==========
    if is_main_process:
        print(f"Loading configuration from {args.config}...")
    config = scRegNetConfig.from_yaml(args.config)

    if args.epochs is not None:
        config.pretrain.num_epochs = args.epochs
    if args.batch_size is not None:
        config.pretrain.batch_size = args.batch_size
    if args.lr is not None:
        config.pretrain.learning_rate = args.lr
    if args.mask_rate is not None:
        config.pretrain.mask_rate = args.mask_rate
    if args.device is not None:
        config.device = args.device

    # Validate config
    config.validate()

    if is_main_process:
        print(config)
        print()

    # ========== Setup ==========
    checkpoint_dir = Path(config.checkpoint_dir)
    if is_main_process:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path(config.log_dir)
    if is_main_process:
        logger = setup_logging(log_dir, config.experiment_name)
    else:
        logging.basicConfig(level=logging.WARNING)
        logger = logging.getLogger(__name__)
    set_seed(config.random_seed + rank)
    if is_main_process:
        logger.info(f"Random seed set to {config.random_seed} (rank {rank})")
    if world_size > 1:
        device = torch.device(f'cuda:{local_rank}')
        if is_main_process:
            logger.info(f"Distributed training on {world_size} GPUs")
            logger.info(f"  Rank {rank} using device: cuda:{local_rank}")
    else:
        device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")

    # ========== Load Data Artifacts ==========
    logger.info("\n" + "="*80)
    logger.info("LOADING DATA ARTIFACTS")
    logger.info("="*80)

    # Load gene features
    logger.info(f"\n1. Loading hybrid gene features...")
    gene_features = load_hybrid_features(config.data.gene_features_path)
    logger.info(f"Loaded {gene_features.features.shape}")

    # Filter genes by biological channel coverage (teacher/regulation/network)
    min_channels = getattr(config.model, 'min_gene_channels', 2)  # Default to 2 for better coverage
    logger.info(f"\n2. Filtering genes by channel coverage (min_channels={min_channels})...")
    gene_features, gene_index_mapping = filter_gene_features(gene_features, min_channels=min_channels)
    logger.info(f"Filtered to {gene_features.features.shape}")

    # Load shard manifest
    logger.info(f"\n3. Loading shard manifest...")
    manifest = load_shard_manifest(config.data.manifest_path)

    # Load normalization stats
    logger.info(f"\n4. Loading normalization statistics...")
    norm_stats = load_norm_stats(manifest.norm_stats_path)
    logger.info(f"Mean: {norm_stats['mean'].shape}, Std: {norm_stats['std'].shape}")

    # Filter normalization stats to match filtered genes
    norm_stats = filter_norm_stats(norm_stats, gene_index_mapping)

    # Build or load gene graph
    logger.info(f"\n5. Building gene graph...")
    if config.data.gene_graph_path is not None and Path(config.data.gene_graph_path).exists():
        logger.info(f"Loading STRING graph from {config.data.gene_graph_path}")
        try:
            edge_index = load_string_graph(
                config.data.gene_graph_path,
                gene_features.gene_ids
            )
        except NotImplementedError:
            logger.warning("   STRING loader not implemented, falling back to k-NN")
            edge_index = build_knn_graph(
                gene_features.features,
                k=config.data.knn_k,
                metric=config.data.knn_metric
            )
    else:
        logger.info(f"   Building k-NN graph (k={config.data.knn_k}, metric={config.data.knn_metric})")
        edge_index = build_knn_graph(
            gene_features.features,
            k=config.data.knn_k,
            metric=config.data.knn_metric
        )
    logger.info(f"   ✓ Gene graph: {edge_index.shape[1]:,} edges")

    # Remap gene graph to filtered gene indices
    edge_index = remap_gene_graph(edge_index, gene_index_mapping)

    # ========== Create Datasets ==========
    logger.info("\n" + "="*80)
    logger.info("CREATING DATASETS")
    logger.info("="*80)

    if args.pilot:
        logger.info("\nPILOT MODE: Using only audit shards")
        train_dataset = create_stageA_dataset(
            manifest, gene_features, edge_index, split='audit', cache_shards=True,
            gene_index_mapping=gene_index_mapping
        )
        val_dataset = create_stageA_dataset(
            manifest, gene_features, edge_index, split='audit', cache_shards=True,
            gene_index_mapping=gene_index_mapping
        )
    else:
        logger.info("\nCreating full train/val datasets...")
        train_dataset = create_stageA_dataset(
            manifest, gene_features, edge_index, split='train', cache_shards=False,
            gene_index_mapping=gene_index_mapping
        )
        val_dataset = create_stageA_dataset(
            manifest, gene_features, edge_index, split='validation', cache_shards=True,
            gene_index_mapping=gene_index_mapping
        )

    if is_main_process:
        logger.info(f"\nDataset sizes:")
        logger.info(f"  Train: {len(train_dataset):,} cells")
        logger.info(f"  Val:   {len(val_dataset):,} cells")
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False
        )
        shuffle_train = False  
    else:
        train_sampler = None
        val_sampler = None
        shuffle_train = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.pretrain.batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,  # Drop last incomplete batch
        persistent_workers=True,  
        prefetch_factor=4  # Prefetch 4 batches per worker (default: 2)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.pretrain.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=4
    )

    if is_main_process:
        logger.info(f"\nDataLoader configuration:")
        logger.info(f"  Batch size per GPU: {config.pretrain.batch_size}")
        if world_size > 1:
            logger.info(f"  Effective batch size: {config.pretrain.batch_size * world_size}")
        logger.info(f"  Train batches per GPU: {len(train_loader):,}")
        logger.info(f"  Val batches per GPU: {len(val_loader):,}")
        logger.info(f"  Workers: {config.num_workers}")

    # ========== Initialize Model ==========
    logger.info("\n" + "="*80)
    logger.info("INITIALIZING MODEL")
    logger.info("="*80)

    model = scRegNet(**config.get_model_kwargs())
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"\nModel architecture:")
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info(f"  Gene encoder: {sum(p.numel() for p in model.gene_encoder.parameters()):,}")
    logger.info(f"  Cell encoder: {sum(p.numel() for p in model.cell_encoder.parameters()):,}")
    logger.info(f"  Decoder: {sum(p.numel() for p in model.conditional_decoder.parameters()):,}")
    model.freeze_components(stage='A')
    use_torch_compile = getattr(config.pretrain, 'use_torch_compile', False)
    if use_torch_compile:
        try:
            if is_main_process:
                logger.info(f"\nCompiling model with torch.compile()...")
            model = torch.compile(model, mode='reduce-overhead')
            if is_main_process:
                logger.info(f"   Model compiled successfully")
        except Exception as e:
            if is_main_process:
                logger.warning(f"   torch.compile() failed: {e}")
                logger.warning(f"   Continuing without compilation")
    if world_size > 1:
        if is_main_process:
            logger.info(f"   Effective batch size: {config.pretrain.batch_size} × {world_size} = {config.pretrain.batch_size * world_size}")
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    else:
        if is_main_process:
            logger.info(f"\nUsing single GPU: {device}")

    # ========== Initialize Trainer ==========
    logger.info("\n" + "="*80)
    logger.info("INITIALIZING TRAINER")
    logger.info("="*80)

    trainer = PretrainTrainer(
        model=model,
        mask_rate=config.pretrain.mask_rate,
        learning_rate=config.pretrain.learning_rate,
        weight_decay=config.pretrain.weight_decay,
        beta_anneal_epochs=config.pretrain.beta_anneal_epochs,
        variance_reg_weight=config.pretrain.variance_reg_weight,
        center_loss_weight=config.pretrain.center_loss_weight,
        gradient_accumulation_steps=config.pretrain.gradient_accumulation_steps,
        use_wandb=config.use_wandb,
        use_cell_types=False, 
        gene_encoder_update_freq=getattr(config.pretrain, 'gene_encoder_update_freq', 5),  # Cache gene embeddings
        use_amp=False
    )

    logger.info(f"\nTraining configuration:")
    logger.info(f"  Epochs: {config.pretrain.num_epochs}")
    logger.info(f"  Physical batch size: {config.pretrain.batch_size}")
    logger.info(f"  Gradient accumulation steps: {config.pretrain.gradient_accumulation_steps}")
    logger.info(f"  Effective batch size: {config.pretrain.batch_size * config.pretrain.gradient_accumulation_steps}")
    logger.info(f"  Learning rate: {config.pretrain.learning_rate}")
    logger.info(f"  Weight decay: {config.pretrain.weight_decay}")
    logger.info(f"  Mask rate: {config.pretrain.mask_rate}")
    logger.info(f"  Beta annealing: {config.pretrain.beta_anneal_epochs} epochs")

    # ========== Training ==========
    logger.info("\n" + "="*80)
    logger.info("STARTING TRAINING")
    logger.info("="*80 + "\n")
    gene_features_tensor = torch.tensor(gene_features.features, dtype=torch.float32)
    gene_vocabulary = gene_features.gene_ids.tolist()
    config_save_path = checkpoint_dir / f"{config.experiment_name}_config.yaml"
    config.save_yaml(str(config_save_path))
    logger.info(f"Saved configuration to {config_save_path}\n")
    checkpoint_every_n_epochs = getattr(config.pretrain, 'checkpoint_every_n_epochs', None)
    early_stopping_patience = getattr(config.pretrain, 'early_stopping_patience', None)
    early_stopping_min_delta = getattr(config.pretrain, 'early_stopping_min_delta', 0.001)

    # Train
    try:
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            num_epochs=config.pretrain.num_epochs,
            save_path=str(checkpoint_dir),
            save_frequency=config.pretrain.save_frequency,
            checkpoint_every_n_epochs=checkpoint_every_n_epochs,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            resume_from=args.resume if args.resume else None,
            gene_vocabulary=gene_vocabulary,
            gene_features=gene_features_tensor,
            gene_graph=edge_index,
            norm_stats=norm_stats
        )
    except KeyboardInterrupt:
        if is_main_process:
            logger.info("\n\nTraining interrupted by user. Saving checkpoint...")
            trainer.save_checkpoint(
                f"{checkpoint_dir}/interrupted_checkpoint.pth",
                epoch=trainer.scheduler.last_epoch,
                metrics={'interrupted': True},
                gene_vocabulary=gene_vocabulary,
                gene_features=gene_features_tensor,
                gene_graph=edge_index,
                norm_stats=norm_stats
            )
            logger.info("Checkpoint saved. Exiting.")
        cleanup_distributed()
        sys.exit(0)
    finally:
        cleanup_distributed()

    if is_main_process:
        logger.info("\n" + "="*80)
        logger.info("TRAINING COMPLETE")
        logger.info("="*80)
        logger.info(f"\nCheckpoints saved to: {checkpoint_dir}")
        logger.info(f"Best model: {checkpoint_dir}/pretrain_best.pth")
        logger.info(f"Latest model: {checkpoint_dir}/pretrain_epoch_{config.pretrain.num_epochs}.pth")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        cleanup_distributed()
        raise
