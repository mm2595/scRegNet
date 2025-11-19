import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, List
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
import wandb


class AdaptTrainer:
    """
    Trainer for Adapt stage: Domain adaptation to new datasets.
    Supports three modes:
    - 'zero-shot': Pure inference without training (evaluate generalization)
    - 'FT-U': Unsupervised adaptation via masked reconstruction
    - 'FT-F': Few-shot adaptation with limited edge labels
    """

    def __init__(
        self,
        model: nn.Module,
        frozen_gene_embeddings: torch.Tensor,
        mode: str = 'zero-shot',
        learning_rate: float = 1e-4,
        edge_learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        mask_rate: float = 0.15,
        reconstruction_weight: float = 1.0,
        edge_weight: float = 1.0,
        device: str = 'cpu',
        use_wandb: bool = False
    ):
        self.model = model
        self.frozen_gene_embeddings = frozen_gene_embeddings.to(device)
        self.mode = mode
        self.learning_rate = learning_rate
        self.edge_learning_rate = edge_learning_rate
        self.weight_decay = weight_decay
        self.mask_rate = mask_rate
        self.reconstruction_weight = reconstruction_weight
        self.edge_weight = edge_weight
        self.device = device
        self.use_wandb = use_wandb

        # Move model to device
        self.model = self.model.to(device)

        # Configure adaptation mode
        self._configure_mode()
        if self.mode != 'zero-shot':
            self._setup_optimizer()
        else:
            self.optimizer = None
            self.scheduler = None

    def _configure_mode(self):
        """Configure components based on adaptation mode."""
        if self.mode == 'zero-shot':
            # Zero-shot: Freeze everything - pure inference
            for param in self.model.parameters():
                param.requires_grad = False
            print("Mode: Zero-shot - All components frozen (inference only)")
            print("Evaluating foundation model generalization to new domain")

        elif self.mode == 'FT-U':
            # Unlabeled adaptation: Update cell encoder only
            self.model.freeze_components(stage='finetune_unlabeled')
            print("Mode FT-U: Adapting to new domain without labels")
            print("Frozen - Gene Encoder, GRN Head, Decoder | Training - Cell Encoder")

        elif self.mode == 'FT-F':
            # Few-shot: Update GRN head and cell encoder
            self.model.freeze_components(stage='finetune_fewshot')
            print("Mode FT-F: Few-shot adaptation with limited labels")
            print("Frozen - Gene Encoder, Decoder | Training - GRN Head, Cell Encoder")

        else:
            raise ValueError(f"Unknown adaptation mode: {self.mode}")

    def _setup_optimizer(self):
        """Set up optimizer based on mode."""
        param_groups = []

        # Cell encoder parameters
        cell_params = [p for p in self.model.cell_encoder.parameters() if p.requires_grad]
        if cell_params:
            param_groups.append({
                'params': cell_params,
                'lr': self.learning_rate,
                'name': 'cell_encoder'
            })

        # GRN head parameters (for FT-F mode)
        if self.mode == 'FT-F':
            grn_params = [p for p in self.model.grn_head.parameters() if p.requires_grad]
            if grn_params:
                param_groups.append({
                    'params': grn_params,
                    'lr': self.edge_learning_rate,
                    'name': 'grn_head'
                })

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.weight_decay
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=20,
            eta_min=self.learning_rate * 0.1
        )

    def evaluate_edge_prediction(
        self,
        cell_loader: DataLoader,
        edge_loader: DataLoader,
        return_predictions: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate edge prediction on adaptation data (zero-shot evaluation).
        Args:
            cell_loader: DataLoader for cell expression data
            edge_loader: DataLoader for edge labels (TF->target pairs)
            return_predictions: Whether to return predictions along with metrics

        Returns:
            Dictionary containing evaluation metrics (AUROC, AUPRC, Accuracy)
        """
        self.model.eval()

        all_edge_probs = []
        all_edge_labels = []
        all_edge_indices = []

        with torch.no_grad():
            # Step 1: Compute cell embeddings for all cells in dataset
            all_cell_embeddings = []

            for batch in cell_loader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                # Forward pass to get cell embeddings
                outputs = self.model(
                    frozen_gene_embeddings=self.frozen_gene_embeddings,
                    standardized_expression=batch['standardized_expression'],
                    protocol_ids=batch['protocol_ids'],
                    tissue_ids=batch['tissue_ids'],
                    species_ids=batch['species_ids'],
                    cell_type_ids=batch.get('cell_type_ids', None),
                    return_embeddings=True
                )

                all_cell_embeddings.append(outputs['s_c'])

            # Concatenate all cell embeddings
            s_c = torch.cat(all_cell_embeddings, dim=0)  # (N_cells, cell_embed_dim)

            # Step 2: Predict edges using aggregated cell embeddings
            for batch in edge_loader:
                edge_indices = batch['edge_indices'].to(self.device)  # (N_edges, 2)
                edge_labels = batch['edge_labels'].to(self.device)  # (N_edges,)

                # Use mean cell embedding (represents cell-type context)
                s_c_mean = s_c.mean(dim=0, keepdim=True)  # (1, cell_embed_dim)

                # Predict edges using GRN head
                grn_output = self.model.grn_head(
                    z_g=self.frozen_gene_embeddings,  # (n_genes, gene_latent_dim)
                    s_c=s_c_mean,
                    edge_indices=edge_indices,
                    return_operator=False
                )

                edge_probs = grn_output['edge_probs']  # (N_edges,)

                all_edge_probs.append(edge_probs.cpu().numpy())
                all_edge_labels.append(edge_labels.cpu().numpy())
                all_edge_indices.append(edge_indices.cpu().numpy())

        # Concatenate all predictions
        edge_probs = np.concatenate(all_edge_probs, axis=0)
        edge_labels = np.concatenate(all_edge_labels, axis=0)
        edge_indices = np.concatenate(all_edge_indices, axis=0)

        # Compute metrics
        metrics = self._compute_edge_metrics(edge_probs, edge_labels)

        # Log to wandb if enabled
        if self.use_wandb:
            wandb.log({'adapt/zero_shot': metrics})

        if return_predictions:
            return metrics, {
                'edge_probs': edge_probs,
                'edge_labels': edge_labels,
                'edge_indices': edge_indices
            }
        else:
            return metrics

    def _compute_edge_metrics(
        self,
        edge_probs: np.ndarray,
        edge_labels: np.ndarray
    ) -> Dict[str, float]:
        """Compute edge prediction metrics."""
        # Binary predictions (threshold 0.5)
        edge_preds = (edge_probs >= 0.5).astype(int)

        # Accuracy
        accuracy = accuracy_score(edge_labels, edge_preds)

        # AUROC
        try:
            auroc = roc_auc_score(edge_labels, edge_probs)
        except ValueError:
            auroc = 0.5  # If only one class present

        # AUPRC
        try:
            auprc = average_precision_score(edge_labels, edge_probs)
        except ValueError:
            auprc = edge_labels.mean()  # Baseline

        return {
            'accuracy': accuracy,
            'auroc': auroc,
            'auprc': auprc,
            'n_edges': len(edge_labels),
            'pos_ratio': edge_labels.mean()
        }

    def create_random_mask(
        self,
        expression: torch.Tensor,
        mask_rate: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Create random mask for expression matrix.

        Args:
            expression: Expression matrix (batch_size, n_genes)
            mask_rate: Fraction of entries to mask

        Returns:
            mask: Boolean mask
            masked_indices: (cell_indices, gene_indices)
            masked_values: Original values at masked positions
        """
        batch_size, n_genes = expression.shape
        mask = torch.rand(batch_size, n_genes) < mask_rate
        cell_indices, gene_indices = torch.where(mask)
        masked_values = expression[mask]
        return mask, (cell_indices, gene_indices), masked_values

    def train_epoch_unlabeled(
        self,
        dataloader: DataLoader,
        epoch: int,
        total_epochs: int
    ) -> Dict[str, float]:
        """
        Train for one epoch in FT-U mode (unlabeled).

        Args:
            dataloader: Training data loader
            epoch: Current epoch number
            total_epochs: Total number of epochs

        Returns:
            Dictionary of average losses
        """
        self.model.train()
        losses = {
            'total': 0,
            'reconstruction': 0
        }

        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}/{total_epochs} (FT-U)')

        for batch_idx, batch in enumerate(progress_bar):
            device = next(self.model.parameters()).device
            batch = self._batch_to_device(batch, device)

            # Create mask for reconstruction
            mask, masked_indices, masked_values = self.create_random_mask(
                batch['standardized_expression'],
                self.mask_rate
            )

            # Forward pass with masked reconstruction
            outputs = self.model(
                gene_features=batch['gene_features'],
                edge_index=batch['edge_index'],
                standardized_expression=batch['standardized_expression'],
                protocol_ids=batch['protocol_ids'],
                tissue_ids=batch['tissue_ids'],
                species_ids=batch['species_ids'],
                cell_type_ids=batch.get('cell_type_ids', None),
                masked_positions=masked_indices
            )

            # Reconstruction loss anchors to pretrained space
            recon_loss = F.mse_loss(
                outputs['reconstructions'],
                masked_values
            )

            total_loss = self.reconstruction_weight * recon_loss

            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Update losses
            losses['total'] += total_loss.item()
            losses['reconstruction'] += recon_loss.item()

            # Update progress bar
            progress_bar.set_postfix({
                'loss': total_loss.item(),
                'recon': recon_loss.item()
            })

        # Average losses
        num_batches = len(dataloader)
        for key in losses:
            losses[key] /= num_batches

        # Step scheduler
        self.scheduler.step()

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'adapt/epoch': epoch,
                **{f'adapt/{k}': v for k, v in losses.items()},
                'adapt/lr': self.scheduler.get_last_lr()[0]
            })

        return losses

    def train_epoch_fewshot(
        self,
        dataloader: DataLoader,
        edge_dataloader: Optional[DataLoader],
        epoch: int,
        total_epochs: int
    ) -> Dict[str, float]:
        """
        Train for one epoch in FT-F mode (few-shot).

        Args:
            dataloader: Training data loader
            edge_dataloader: Edge data loader (can be small)
            epoch: Current epoch number
            total_epochs: Total number of epochs

        Returns:
            Dictionary of average losses
        """
        self.model.train()
        losses = {
            'total': 0,
            'reconstruction': 0,
            'edge_loss': 0
        }

        # Create iterator for edge data (may be smaller than main data)
        edge_iter = iter(edge_dataloader) if edge_dataloader else None

        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}/{total_epochs} (FT-F)')

        for batch_idx, batch in enumerate(progress_bar):
            device = next(self.model.parameters()).device
            batch = self._batch_to_device(batch, device)

            total_loss = 0

            # 1. Reconstruction loss (anchoring)
            mask, masked_indices, masked_values = self.create_random_mask(
                batch['standardized_expression'],
                self.mask_rate * 0.5  # Smaller mask rate for FT-F
            )

            outputs_recon = self.model(
                gene_features=batch['gene_features'],
                edge_index=batch['edge_index'],
                standardized_expression=batch['standardized_expression'],
                protocol_ids=batch['protocol_ids'],
                tissue_ids=batch['tissue_ids'],
                species_ids=batch['species_ids'],
                cell_type_ids=batch.get('cell_type_ids', None),
                masked_positions=masked_indices
            )

            recon_loss = F.mse_loss(
                outputs_recon['reconstructions'],
                masked_values
            )
            total_loss += self.reconstruction_weight * recon_loss
            losses['reconstruction'] += recon_loss.item()

            # 2. Edge loss (if edge data available)
            if edge_iter is not None:
                try:
                    edge_batch = next(edge_iter)
                except StopIteration:
                    # Restart edge iterator if exhausted
                    edge_iter = iter(edge_dataloader)
                    edge_batch = next(edge_iter)

                edge_indices = edge_batch['edge_indices'].to(device)
                edge_labels = edge_batch['edge_labels'].to(device).float()

                outputs_edge = self.model(
                    gene_features=batch['gene_features'],
                    edge_index=batch['edge_index'],
                    standardized_expression=batch['standardized_expression'],
                    protocol_ids=batch['protocol_ids'],
                    tissue_ids=batch['tissue_ids'],
                    species_ids=batch['species_ids'],
                    cell_type_ids=batch.get('cell_type_ids', None),
                    edge_indices=edge_indices
                )

                edge_loss = F.binary_cross_entropy(
                    outputs_edge['edge_probs'].squeeze(),
                    edge_labels,
                    reduction='mean'
                )
                total_loss += self.edge_weight * edge_loss
                losses['edge_loss'] += edge_loss.item()

            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            losses['total'] += total_loss.item()

            # Update progress bar
            progress_bar.set_postfix({
                'loss': total_loss.item(),
                'recon': recon_loss.item(),
                'edge': losses['edge_loss'] / (batch_idx + 1) if edge_iter else 0
            })

        # Average losses
        num_batches = len(dataloader)
        for key in losses:
            losses[key] /= num_batches

        # Step scheduler
        self.scheduler.step()

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'adapt/epoch': epoch,
                **{f'adapt/{k}': v for k, v in losses.items()},
                'adapt/lr': self.scheduler.get_last_lr()[0]
            })

        return losses

    def validate(
        self,
        dataloader: DataLoader,
        edge_dataloader: Optional[DataLoader] = None,
        epoch: int = 0
    ) -> Dict[str, float]:
        """
        Validate the adapted model.

        Args:
            dataloader: Validation data loader
            edge_dataloader: Optional edge data loader (for FT-F)
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        metrics = {
            'val_reconstruction': 0
        }

        with torch.no_grad():
            # Reconstruction validation
            for batch in dataloader:
                device = next(self.model.parameters()).device
                batch = self._batch_to_device(batch, device)

                mask, masked_indices, masked_values = self.create_random_mask(
                    batch['standardized_expression'],
                    self.mask_rate
                )

                outputs = self.model(
                    gene_features=batch['gene_features'],
                    edge_index=batch['edge_index'],
                    standardized_expression=batch['standardized_expression'],
                    protocol_ids=batch['protocol_ids'],
                    tissue_ids=batch['tissue_ids'],
                    species_ids=batch['species_ids'],
                    cell_type_ids=batch.get('cell_type_ids', None),
                    masked_positions=masked_indices
                )

                recon_loss = F.mse_loss(outputs['reconstructions'], masked_values)
                metrics['val_reconstruction'] += recon_loss.item()

            metrics['val_reconstruction'] /= len(dataloader)

            # Edge validation (if applicable)
            if self.mode == 'FT-F' and edge_dataloader is not None:
                all_preds = []
                all_labels = []

                for edge_batch in edge_dataloader:
                    # Use first batch of cell data for context
                    cell_batch = next(iter(dataloader))
                    cell_batch = self._batch_to_device(cell_batch, device)

                    edge_indices = edge_batch['edge_indices'].to(device)
                    edge_labels = edge_batch['edge_labels'].to(device).float()

                    outputs = self.model(
                        gene_features=cell_batch['gene_features'],
                        edge_index=cell_batch['edge_index'],
                        standardized_expression=cell_batch['standardized_expression'],
                        protocol_ids=cell_batch['protocol_ids'],
                        tissue_ids=cell_batch['tissue_ids'],
                        species_ids=cell_batch['species_ids'],
                        cell_type_ids=cell_batch.get('cell_type_ids', None),
                        edge_indices=edge_indices
                    )

                    preds = outputs['edge_probs'].squeeze().cpu().numpy()
                    labels = edge_labels.cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(labels)

                all_preds = np.array(all_preds)
                all_labels = np.array(all_labels)
                metrics['val_edge_accuracy'] = ((all_preds > 0.5) == all_labels).mean()

                if len(np.unique(all_labels)) > 1:
                    from sklearn.metrics import roc_auc_score
                    metrics['val_edge_auroc'] = roc_auc_score(all_labels, all_preds)

        # Log to wandb
        if self.use_wandb:
            wandb.log({
                'adapt/epoch': epoch,
                **{f'adapt/{k}': v for k, v in metrics.items()}
            })

        return metrics

    def adapt(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        edge_dataloader: Optional[DataLoader] = None,
        val_edge_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 20,
        save_path: Optional[str] = None,
        save_frequency: int = 5
    ):
        """
        Full adaptation loop.

        Args:
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            edge_dataloader: Edge data loader (for FT-F mode)
            val_edge_dataloader: Validation edge data loader
            num_epochs: Number of epochs to adapt
            save_path: Path to save checkpoints
            save_frequency: Save checkpoint every N epochs
        """
        print(f"Starting Adapt: Domain Adaptation (Mode {self.mode})")
        print(f"Adapting for {num_epochs} epochs")

        if self.mode == 'FT-F' and edge_dataloader is None:
            print("Warning: FT-F mode requires edge data. Falling back to reconstruction only.")

        best_val_loss = float('inf')

        for epoch in range(1, num_epochs + 1):
            # Training
            if self.mode == 'FT-U':
                train_losses = self.train_epoch_unlabeled(
                    train_dataloader,
                    epoch,
                    num_epochs
                )
            else:  # FT-F
                train_losses = self.train_epoch_fewshot(
                    train_dataloader,
                    edge_dataloader,
                    epoch,
                    num_epochs
                )

            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - Loss: {train_losses['total']:.4f}, "
                  f"Recon: {train_losses['reconstruction']:.4f}", end='')
            if 'edge_loss' in train_losses and train_losses['edge_loss'] > 0:
                print(f", Edge: {train_losses['edge_loss']:.4f}", end='')
            print()

            # Validation
            if val_dataloader is not None:
                val_metrics = self.validate(
                    val_dataloader,
                    val_edge_dataloader if self.mode == 'FT-F' else None,
                    epoch
                )
                print(f"Val - Recon: {val_metrics['val_reconstruction']:.4f}", end='')
                if 'val_edge_accuracy' in val_metrics:
                    print(f", Edge Acc: {val_metrics['val_edge_accuracy']:.4f}", end='')
                    if 'val_edge_auroc' in val_metrics:
                        print(f", AUROC: {val_metrics['val_edge_auroc']:.4f}", end='')
                print()

                # Save best model
                if val_metrics['val_reconstruction'] < best_val_loss:
                    best_val_loss = val_metrics['val_reconstruction']
                    if save_path:
                        self.save_checkpoint(
                            f"{save_path}/adapt_best.pth",
                            epoch,
                            val_metrics
                        )

            # Regular checkpoint
            if save_path and epoch % save_frequency == 0:
                self.save_checkpoint(
                    f"{save_path}/adapt_epoch_{epoch}.pth",
                    epoch,
                    train_losses
                )

        print(f"\nAdaptation completed!")
        print(f"Best validation reconstruction loss: {best_val_loss:.4f}")

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """Save adaptation checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'mode': self.mode,
            'mask_rate': self.mask_rate
        }, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load adaptation checkpoint."""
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