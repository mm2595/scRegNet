import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from typing import Dict, Optional, List, Tuple
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
import wandb


class FinetuneTrainer:
    def __init__(
        self,
        model: nn.Module,
        frozen_gene_embeddings: torch.Tensor,
        mode: str = 'S0',
        learning_rate: float = 1e-3,
        cell_encoder_lr_factor: float = 0.1,
        weight_decay: float = 1e-5,
        consistency_weight: float = 0.1,
        class_balance: bool = True,
        use_wandb: bool = False
    ):
        self.model = model
        self.frozen_gene_embeddings = frozen_gene_embeddings  # Frozen from Stage A
        self.mode = mode
        self.learning_rate = learning_rate
        self.cell_encoder_lr_factor = cell_encoder_lr_factor
        self.weight_decay = weight_decay
        self.consistency_weight = consistency_weight
        self.class_balance = class_balance
        self.use_wandb = use_wandb
        self._configure_freezing()
        self._setup_optimizer()

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

    def _configure_freezing(self):
        """Configure component freezing based on mode."""
        if self.mode == 'S0':
            # Freeze decoder and cell tower
            self.model.freeze_components(stage='B')
            print("Mode S0: Frozen - Gene Encoder, Cell Encoder, Decoder | Training - GRN Head")

        elif self.mode == 'S1':
            # Freeze decoder, lightly unfreeze cell tower
            self.model.freeze_components(stage='B_S1')
            print("Mode S1: Frozen - Gene Encoder, Decoder | Training - GRN Head, Cell Encoder (small LR)")

        elif self.mode == 'S2':
            raise NotImplementedError("S2 mode with LoRA adapters not yet implemented")

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _setup_optimizer(self):
        """Set up optimizer with different learning rates for different components."""
        param_groups = []

        # GRN head parameters (full learning rate)
        grn_params = [p for p in self.model.grn_head.parameters() if p.requires_grad]
        if grn_params:
            param_groups.append({
                'params': grn_params,
                'lr': self.learning_rate,
                'name': 'grn_head'
            })

        # Cell encoder parameters (reduced learning rate if mode S1)
        if self.mode == 'S1':
            cell_params = [p for p in self.model.cell_encoder.parameters() if p.requires_grad]
            if cell_params:
                param_groups.append({
                    'params': cell_params,
                    'lr': self.learning_rate * self.cell_encoder_lr_factor,
                    'name': 'cell_encoder'
                })

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.weight_decay
        )

    def prepare_edge_batch(
        self,
        edge_indices: torch.Tensor,
        edge_labels: torch.Tensor,
        balance_classes: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare balanced batch of edges.

        Args:
            edge_indices: Edge indices (N, 2)
            edge_labels: Edge labels (N,)
            balance_classes: Whether to balance positive/negative samples

        Returns:
            Balanced edge indices and labels
        """
        if not balance_classes:
            return edge_indices, edge_labels

        # Separate positive and negative edges
        pos_mask = edge_labels == 1
        neg_mask = edge_labels == 0

        pos_edges = edge_indices[pos_mask]
        neg_edges = edge_indices[neg_mask]

        # Balance by undersampling majority class
        n_pos = pos_edges.size(0)
        n_neg = neg_edges.size(0)
        n_samples = min(n_pos, n_neg)

        if n_samples == 0:
            return edge_indices, edge_labels

        # Sample balanced subset
        pos_idx = torch.randperm(n_pos)[:n_samples]
        neg_idx = torch.randperm(n_neg)[:n_samples]

        balanced_edges = torch.cat([pos_edges[pos_idx], neg_edges[neg_idx]], dim=0)
        balanced_labels = torch.cat([
            torch.ones(n_samples),
            torch.zeros(n_samples)
        ])

        # Shuffle
        perm = torch.randperm(balanced_edges.size(0))
        return balanced_edges[perm], balanced_labels[perm]

    def train_epoch(
        self,
        dataloader: DataLoader,
        edge_dataloader: DataLoader,
        epoch: int,
        total_epochs: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            dataloader: Cell data loader
            edge_dataloader: Edge data loader with labels
            epoch: Current epoch number
            total_epochs: Total number of epochs

        Returns:
            Dictionary of average losses and metrics
        """
        self.model.train()
        losses = {
            'total': 0,
            'edge_loss': 0,
            'consistency': 0
        }
        metrics = {
            'accuracy': 0,
            'auroc': 0,
            'auprc': 0
        }

        progress_bar = tqdm(
            zip(dataloader, edge_dataloader),
            desc=f'Epoch {epoch}/{total_epochs}',
            total=min(len(dataloader), len(edge_dataloader))
        )

        all_preds = []
        all_labels = []

        for batch_idx, (cell_batch, edge_batch) in enumerate(progress_bar):
            # Move to device
            device = next(self.model.parameters()).device
            cell_batch = self._batch_to_device(cell_batch, device)
            edge_indices = edge_batch['edge_indices'].to(device)
            edge_labels = edge_batch['edge_labels'].to(device).float()
            if self.class_balance:
                edge_indices, edge_labels = self.prepare_edge_batch(
                    edge_indices,
                    edge_labels,
                    balance_classes=True
                )
            outputs = self.model(
                frozen_gene_embeddings=self.frozen_gene_embeddings,  
                standardized_expression=cell_batch['standardized_expression'],  
                protocol_ids=cell_batch['protocol_ids'],
                tissue_ids=cell_batch['tissue_ids'],
                species_ids=cell_batch['species_ids'],
                cell_type_ids=cell_batch.get('cell_type_ids', None),
                edge_indices=edge_indices
            )

            # Compute edge loss
            edge_loss = F.binary_cross_entropy(
                outputs['edge_probs'].squeeze(),
                edge_labels,
                reduction='mean'
            )
            losses['edge_loss'] += edge_loss.item()
            total_loss = edge_loss
            if self.mode == 'S1' and self.consistency_weight > 0:
                mask_rate = 0.05
                mask = torch.rand_like(cell_batch['standardized_expression']) < mask_rate
                cell_idx, gene_idx = torch.where(mask)

                if len(cell_idx) > 0:
                    masked_values = cell_batch['standardized_expression'][mask]
                    consistency_outputs = self.model(
                        frozen_gene_embeddings=self.frozen_gene_embeddings,
                        standardized_expression=cell_batch['standardized_expression'],
                        protocol_ids=cell_batch['protocol_ids'],
                        tissue_ids=cell_batch['tissue_ids'],
                        species_ids=cell_batch['species_ids'],
                        cell_type_ids=cell_batch.get('cell_type_ids', None),
                        masked_positions=(cell_idx, gene_idx)
                    )

                    if 'reconstructions' in consistency_outputs:
                        consistency_loss = F.mse_loss(
                            consistency_outputs['reconstructions'],
                            masked_values
                        )
                        total_loss = total_loss + self.consistency_weight * consistency_loss
                        losses['consistency'] += consistency_loss.item()

            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Update total loss
            losses['total'] += total_loss.item()

            # Collect predictions for metrics
            with torch.no_grad():
                preds = outputs['edge_probs'].squeeze().cpu().numpy()
                labels = edge_labels.cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels)

                # Compute batch accuracy
                batch_acc = ((preds > 0.5) == labels).mean()
                metrics['accuracy'] += batch_acc

            # Update progress bar
            progress_bar.set_postfix({
                'loss': total_loss.item(),
                'edge_loss': edge_loss.item(),
                'acc': batch_acc
            })

        # Average losses and metrics
        num_batches = batch_idx + 1
        for key in losses:
            losses[key] /= num_batches
        metrics['accuracy'] /= num_batches

        # Compute epoch-level metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        if len(np.unique(all_labels)) > 1:
            metrics['auroc'] = roc_auc_score(all_labels, all_preds)
            metrics['auprc'] = average_precision_score(all_labels, all_preds)

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'finetune/epoch': epoch,
                **{f'finetune/{k}': v for k, v in losses.items()},
                **{f'finetune/{k}': v for k, v in metrics.items()}
            })

        return {**losses, **metrics}

    def validate(
        self,
        dataloader: DataLoader,
        edge_dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Validate the model.

        Args:
            dataloader: Validation cell data loader
            edge_dataloader: Validation edge data loader
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        metrics = {
            'val_edge_loss': 0,
            'val_accuracy': 0,
            'val_auroc': 0,
            'val_auprc': 0
        }

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for cell_batch, edge_batch in zip(dataloader, edge_dataloader):
                device = next(self.model.parameters()).device
                cell_batch = self._batch_to_device(cell_batch, device)
                edge_indices = edge_batch['edge_indices'].to(device)
                edge_labels = edge_batch['edge_labels'].to(device).float()

                # Forward pass (using frozen gene embeddings)
                outputs = self.model(
                    frozen_gene_embeddings=self.frozen_gene_embeddings,
                    standardized_expression=cell_batch['standardized_expression'],
                    protocol_ids=cell_batch['protocol_ids'],
                    tissue_ids=cell_batch['tissue_ids'],
                    species_ids=cell_batch['species_ids'],
                    cell_type_ids=cell_batch.get('cell_type_ids', None),
                    edge_indices=edge_indices
                )

                # Edge loss
                edge_loss = F.binary_cross_entropy(
                    outputs['edge_probs'].squeeze(),
                    edge_labels,
                    reduction='mean'
                )
                metrics['val_edge_loss'] += edge_loss.item()

                # Collect predictions
                preds = outputs['edge_probs'].squeeze().cpu().numpy()
                labels = edge_labels.cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels)

        # Average loss
        num_batches = len(edge_dataloader)
        metrics['val_edge_loss'] /= num_batches

        # Compute metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        metrics['val_accuracy'] = ((all_preds > 0.5) == all_labels).mean()

        if len(np.unique(all_labels)) > 1:
            metrics['val_auroc'] = roc_auc_score(all_labels, all_preds)
            metrics['val_auprc'] = average_precision_score(all_labels, all_preds)

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'finetune/epoch': epoch,
                **{f'finetune/{k}': v for k, v in metrics.items()}
            })

        return metrics

    def train(
        self,
        train_dataloader: DataLoader,
        train_edge_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        val_edge_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 50,
        save_path: Optional[str] = None,
        save_frequency: int = 10
    ):
        """
        Full training loop for fine-tuning.

        Args:
            train_dataloader: Training cell data loader
            train_edge_dataloader: Training edge data loader
            val_dataloader: Validation cell data loader
            val_edge_dataloader: Validation edge data loader
            num_epochs: Number of epochs to train
            save_path: Path to save checkpoints
            save_frequency: Save checkpoint every N epochs
        """
        print(f"Starting Finetune: Supervised Edge Training (Mode {self.mode})")
        print(f"Training for {num_epochs} epochs")
        print(f"Class balancing: {self.class_balance}")

        best_val_auroc = 0

        for epoch in range(1, num_epochs + 1):
            # Training
            train_metrics = self.train_epoch(
                train_dataloader,
                train_edge_dataloader,
                epoch,
                num_epochs
            )

            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - Loss: {train_metrics['total']:.4f}, "
                  f"Edge Loss: {train_metrics['edge_loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"AUROC: {train_metrics['auroc']:.4f}")

            # Validation
            if val_dataloader is not None and val_edge_dataloader is not None:
                val_metrics = self.validate(
                    val_dataloader,
                    val_edge_dataloader,
                    epoch
                )
                print(f"Val - Edge Loss: {val_metrics['val_edge_loss']:.4f}, "
                      f"Acc: {val_metrics['val_accuracy']:.4f}, "
                      f"AUROC: {val_metrics['val_auroc']:.4f}")

                # Learning rate scheduling
                self.scheduler.step(val_metrics['val_edge_loss'])

                # Save best model
                if val_metrics['val_auroc'] > best_val_auroc:
                    best_val_auroc = val_metrics['val_auroc']
                    if save_path:
                        self.save_checkpoint(
                            f"{save_path}/finetune_best.pth",
                            epoch,
                            val_metrics
                        )

            # Regular checkpoint
            if save_path and epoch % save_frequency == 0:
                self.save_checkpoint(
                    f"{save_path}/finetune_epoch_{epoch}.pth",
                    epoch,
                    train_metrics
                )

        print("\nFine-tuning completed!")
        print(f"Best validation AUROC: {best_val_auroc:.4f}")

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """Save training checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'mode': self.mode
        }, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"Checkpoint loaded from {path}")
        return checkpoint['epoch'], checkpoint['metrics']

    def _batch_to_device(self, batch: Dict, device: torch.device) -> Dict:
        """Move batch to device."""
        return {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }