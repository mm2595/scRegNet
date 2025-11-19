import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm
import wandb


class PretrainTrainer:
    def __init__(
        self,
        model: nn.Module,
        mask_rate: float = 0.15,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        beta_anneal_epochs: int = 50,
        variance_reg_weight: float = 0.0,  
        center_loss_weight: float = 0.0,   
        gradient_accumulation_steps: int = 1, 
        use_wandb: bool = False,
        use_cell_types: bool = False,       
        gene_encoder_update_freq: int = 5,  
        use_amp: bool = True  
    ):
        self.model = model
        self.mask_rate = mask_rate
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta_anneal_epochs = beta_anneal_epochs
        self.variance_reg_weight = variance_reg_weight
        self.center_loss_weight = center_loss_weight
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_wandb = use_wandb
        self.use_cell_types = use_cell_types
        self.gene_encoder_update_freq = gene_encoder_update_freq
        self.use_amp = use_amp

        # Cache for gene embeddings (updated every N batches)
        self.cached_gene_embeddings = None
        self.cached_gene_logvar = None
        self.gene_encoder_step = 0

        # Mixed precision scaler
        self.scaler = GradScaler() if use_amp else None

        # Set up optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=beta_anneal_epochs,
            eta_min=learning_rate * 0.1
        )

    def _get_model(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    def _is_main_process(self):
        return not dist.is_initialized() or dist.get_rank() == 0

    def create_random_mask(
        self,
        expression: torch.Tensor,
        mask_rate: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, n_genes = expression.shape
        mask = torch.zeros(batch_size, n_genes, dtype=torch.bool, device=expression.device)

        for gene_idx in range(n_genes):
            # Number of cells to mask for this gene
            n_mask = int(batch_size * mask_rate)

            # Randomly select cells to mask for this gene
            perm = torch.randperm(batch_size, device=expression.device)
            mask_cells = perm[:n_mask]

            # Set mask
            mask[mask_cells, gene_idx] = True

        # Get masked indices
        cell_indices, gene_indices = torch.where(mask)

        # Get masked values
        masked_values = expression[mask]

        return mask, (cell_indices, gene_indices), masked_values

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        total_epochs: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.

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
            'reconstruction': 0,
            'kl_divergence': 0,
            'variance_reg': 0,
            'center_loss': 0
        }

        # Anneal beta for VAE
        anneal_progress = min(1.0, epoch / self.beta_anneal_epochs)
        self._get_model().gene_encoder.vae.anneal_beta(epoch, self.beta_anneal_epochs)

        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch}/{total_epochs}')

        num_processed_batches = 0  # Track batches with valid masked positions

        # Zero gradients at the start of the epoch
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            device = next(self.model.parameters()).device
            batch = self._batch_to_device(batch, device)

            # Create mask for reconstruction
            mask, masked_indices, masked_values = self.create_random_mask(
                batch['standardized_expression'],
                self.mask_rate
            )

            # Check if there are any masked positions
            cell_indices, gene_indices = masked_indices
            if len(cell_indices) == 0:
                continue
            # Every N batches: compute gene encoder WITH gradients
            # Other batches: use cached embeddings (no gene encoder gradients)
            compute_gene_gradients = (batch_idx % self.gene_encoder_update_freq == 0)

            # Timing: Start forward pass
            import time
            t_forward_start = time.time()
            with autocast(enabled=self.use_amp):
                if compute_gene_gradients:
                    # Gene encoder participates in gradient computation
                    outputs = self.model(
                        gene_features=batch['gene_features'],
                        edge_index=batch['edge_index'],
                        standardized_expression=batch['standardized_expression'],
                        protocol_ids=batch['protocol_ids'],
                        tissue_ids=batch['tissue_ids'],
                        species_ids=batch['species_ids'],
                        cell_type_ids=batch.get('cell_type_ids', None) if self.use_cell_types else None,
                        masked_positions=masked_indices,
                        return_components=True
                    )

                    # DEBUG: Check gene embeddings
                    if batch_idx == 0 and epoch == 1:
                        print(f"  mu_g (gene embeddings): shape={outputs['mu_g'].shape}, NaN={torch.isnan(outputs['mu_g']).any().item()}, Inf={torch.isinf(outputs['mu_g']).any().item()}")
                        if torch.isnan(outputs['mu_g']).any():
                            print(f"    WARNING: NaN in gene embeddings!")

                    # Cache gene embeddings for next N-1 batches (detached)
                    self.cached_gene_embeddings = outputs['mu_g'].detach()
                    if 'logvar_g' in outputs and outputs['logvar_g'] is not None:
                        self.cached_gene_logvar = outputs['logvar_g'].detach()

                    self.gene_encoder_step += 1
                else:
                    # Use cached gene embeddings (no gene encoder gradients)
                    outputs = self.model(
                        frozen_gene_embeddings=self.cached_gene_embeddings,
                        standardized_expression=batch['standardized_expression'],
                        protocol_ids=batch['protocol_ids'],
                        tissue_ids=batch['tissue_ids'],
                        species_ids=batch['species_ids'],
                        cell_type_ids=batch.get('cell_type_ids', None) if self.use_cell_types else None,
                        masked_positions=masked_indices,
                        return_components=True
                    )

                    # Add cached gene embeddings to outputs for KL loss computation
                    outputs['mu_g'] = self.cached_gene_embeddings
                    if self.cached_gene_logvar is not None:
                        outputs['logvar_g'] = self.cached_gene_logvar

                # DEBUG: Check cell embeddings and decoder outputs
                if batch_idx == 0 and epoch == 1:
                    print(f"  s_c (cell embeddings): shape={outputs['s_c'].shape}, NaN={torch.isnan(outputs['s_c']).any().item()}, Inf={torch.isinf(outputs['s_c']).any().item()}")
                    if torch.isnan(outputs['s_c']).any():
                        print(f"    WARNING: NaN in cell embeddings!")
                    if 'reconstructions' in outputs:
                        print(f"  reconstructions (decoder output): shape={outputs['reconstructions'].shape}, NaN={torch.isnan(outputs['reconstructions']).any().item()}, Inf={torch.isinf(outputs['reconstructions']).any().item()}")
                        if torch.isnan(outputs['reconstructions']).any():
                            nan_count = torch.isnan(outputs['reconstructions']).sum().item()
                            print(f"    ERROR: {nan_count} NaN values in decoder output!")

                # Compute losses
                batch_losses = self._compute_losses(
                    outputs,
                    masked_values,
                    masked_indices,
                    anneal_progress
                )

                # Scale loss by gradient accumulation steps
                loss_scaled = batch_losses['total'] / self.gradient_accumulation_steps

            # Timing: End forward, start backward
            t_forward_end = time.time()
            t_backward_start = time.time()

            # Backward pass with gradient scaling
            if self.use_amp:
                self.scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            # Timing: End backward
            t_backward_end = time.time()
            for key in losses:
                losses[key] += batch_losses[key].item()

            num_processed_batches += 1

            # Timing: Start optimizer step
            t_optim_start = time.time()
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)

                # Optimizer step with mixed precision
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()

            # Timing: End optimizer step
            t_optim_end = time.time()

            # Compute timing stats
            t_forward = t_forward_end - t_forward_start
            t_backward = t_backward_end - t_backward_start
            t_optim = t_optim_end - t_optim_start
            t_total = t_optim_end - t_forward_start

            # Log timing and resource usage every 50 batches
            if batch_idx % 50 == 0:
                import logging
                import subprocess
                logger = logging.getLogger(__name__)

                # Log timing
                logger.info(f"[TIMING] Epoch {epoch} Batch {batch_idx}: Total={t_total:.3f}s (Forward={t_forward:.3f}s [{100*t_forward/t_total:.1f}%], Backward={t_backward:.3f}s [{100*t_backward/t_total:.1f}%], Optim={t_optim:.3f}s [{100*t_optim/t_total:.1f}%]) | Gene encoder: {'WITH' if compute_gene_gradients else 'CACHED'}")

                # Get GPU memory and utilization for all GPUs
                if torch.cuda.is_available():
                    num_gpus = torch.cuda.device_count()

                    # Memory stats from PyTorch
                    memory_stats = []
                    total_peak = 0
                    for gpu_id in range(num_gpus):
                        alloc = torch.cuda.memory_allocated(gpu_id) / 1024**3  # GB
                        reserved = torch.cuda.memory_reserved(gpu_id) / 1024**3  # GB
                        peak = torch.cuda.max_memory_allocated(gpu_id) / 1024**3  # GB
                        total_peak += peak
                        memory_stats.append(f"GPU{gpu_id}: {alloc:.2f}GB alloc, {reserved:.2f}GB reserved, {peak:.2f}GB peak")

                    logger.info(f"[MEMORY] {' | '.join(memory_stats)} | Total peak: {total_peak:.2f}GB")
                    if batch_idx % 500 == 0:
                        try:
                            result = subprocess.run(
                                ['nvidia-smi', '--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5
                            )
                            if result.returncode == 0:
                                logger.info("[GPU_UTILIZATION]")
                                for line in result.stdout.strip().split('\n'):
                                    parts = line.split(', ')
                                    if len(parts) >= 7:
                                        gpu_idx, gpu_util, mem_util, mem_used, mem_total, power, temp = parts
                                        logger.info(f"  GPU{gpu_idx}: Compute={gpu_util}%, Memory={mem_util}%, VRAM={mem_used}/{mem_total}MB, Power={power}W, Temp={temp}°C")
                        except Exception as e:
                            logger.warning(f"  Failed to get GPU utilization: {e}")

            # Update progress bar
            progress_bar.set_postfix({
                'loss': batch_losses['total'].item(),
                'recon': batch_losses['reconstruction'].item(),
                'kl': batch_losses.get('kl_divergence', torch.tensor(0)).item()
            })
        if num_processed_batches % self.gradient_accumulation_steps != 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad()
        if num_processed_batches > 0:
            for key in losses:
                losses[key] /= num_processed_batches
        else:
            for key in losses:
                losses[key] = float('nan')

        # Step scheduler
        self.scheduler.step()
        if self.use_wandb:
            wandb.log({
                'pretrain/epoch': epoch,
                **{f'pretrain/{k}': v for k, v in losses.items()},
                'pretrain/beta': self._get_model().gene_encoder.vae.beta_current,
                'pretrain/lr': self.scheduler.get_last_lr()[0]
            })

        return losses

    def _compute_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        masked_values: torch.Tensor,
        masked_indices: Tuple[torch.Tensor, torch.Tensor],
        anneal_progress: float
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all losses for pretraining.

        Args:
            outputs: Model outputs
            masked_values: True values at masked positions
            masked_indices: Indices of masked positions
            anneal_progress: Beta annealing progress [0, 1]

        Returns:
            Dictionary of losses
        """
        losses = {}
        if 'reconstructions' in outputs:
            masked_values_device = masked_values.to(outputs['reconstructions'].device)
            losses['reconstruction'] = F.mse_loss(
                outputs['reconstructions'],
                masked_values_device
            )

        # KL divergence loss
        if 'mu_g' in outputs and 'logvar_g' in outputs:
            kl_loss = self._get_model().gene_encoder.vae.kl_divergence(
                outputs['mu_g'],
                outputs['logvar_g']
            )
            losses['kl_divergence'] = kl_loss

        # Variance regularization (only if weight > 0)
        if self.variance_reg_weight > 0 and 'mu_g' in outputs:
            var_reg = self._get_model().gene_encoder.vae.variance_regularization(
                outputs['mu_g'],
                weight=self.variance_reg_weight
            )
            losses['variance_reg'] = var_reg
        else:
            device = next(iter(losses.values())).device if losses else 'cpu'
            losses['variance_reg'] = torch.tensor(0.0, device=device)

        if self.center_loss_weight > 0 and 'cell_residual' in outputs:
            center_loss = self._get_model().cell_encoder.center_loss(
                outputs['cell_residual'],
                weight=self.center_loss_weight
            )
            losses['center_loss'] = center_loss
        else:
            device = next(iter(losses.values())).device if losses else 'cpu'
            losses['center_loss'] = torch.tensor(0.0, device=device)
        if 'gene_aux' in outputs:
            sage_features = outputs['gene_aux'].get('sage_features')
            attn_features = outputs['gene_aux'].get('attn_features')

            if sage_features is not None and attn_features is not None:
                sage_norm = F.normalize(sage_features, p=2, dim=-1)
                attn_norm = F.normalize(attn_features, p=2, dim=-1)
                alignment_loss = 1 - (sage_norm * attn_norm).sum(dim=-1).mean()
                losses['alignment'] = 0.1 * alignment_loss

        if losses:
            target_device = next(iter(losses.values())).device
            losses['total'] = sum(v.to(target_device) if hasattr(v, 'to') else torch.tensor(v, device=target_device) for v in losses.values())

        return losses

    def validate(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Validate the model.

        Args:
            dataloader: Validation data loader
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        metrics = {
            'val_loss': 0,
            'val_reconstruction': 0,
            'val_kl': 0
        }

        num_reconstruction_batches = 0  # Track batches with valid reconstructions
        batch_idx = 0  # Track batch index for logging

        with torch.no_grad():
            for batch in dataloader:
                device = next(self.model.parameters()).device
                batch = self._batch_to_device(batch, device)

                # Create mask
                mask, masked_indices, masked_values = self.create_random_mask(
                    batch['standardized_expression'],
                    self.mask_rate
                )

                # Check if there are any masked positions
                cell_indices, gene_indices = masked_indices
                has_masked_positions = len(cell_indices) > 0
                if has_masked_positions:
                    # Forward pass
                    outputs = self.model(
                        gene_features=batch['gene_features'],
                        edge_index=batch['edge_index'],
                        standardized_expression=batch['standardized_expression'],  # Use z-scored log1p(cp10k)
                        protocol_ids=batch['protocol_ids'],
                        tissue_ids=batch['tissue_ids'],
                        species_ids=batch['species_ids'],
                        cell_type_ids=batch.get('cell_type_ids', None) if self.use_cell_types else None,
                        masked_positions=masked_indices
                    )

                    # Compute reconstruction loss
                    if 'reconstructions' in outputs:
                        masked_values_device = masked_values.to(outputs['reconstructions'].device)
                        recon_loss = F.mse_loss(outputs['reconstructions'], masked_values_device)
                        metrics['val_reconstruction'] += recon_loss.item()
                        num_reconstruction_batches += 1
                        if batch_idx < 3:
                            pred_min = outputs['reconstructions'].min().item()
                            pred_max = outputs['reconstructions'].max().item()
                            target_min = masked_values_device.min().item()
                            target_max = masked_values_device.max().item()
                            print(f"  Val Batch {batch_idx}: Loss={recon_loss.item():.4f}, "
                                  f"Pred=[{pred_min:.2f}, {pred_max:.2f}], "
                                  f"Target=[{target_min:.2f}, {target_max:.2f}]")
                else:
                    outputs = self.model(
                        gene_features=batch['gene_features'],
                        edge_index=batch['edge_index'],
                        standardized_expression=batch['standardized_expression'],
                        protocol_ids=batch['protocol_ids'],
                        tissue_ids=batch['tissue_ids'],
                        species_ids=batch['species_ids'],
                        cell_type_ids=batch.get('cell_type_ids', None) if self.use_cell_types else None,
                        masked_positions=None  # No masking for this batch
                    )
                if 'mu_g' in outputs and 'logvar_g' in outputs:
                    kl_loss = self._get_model().gene_encoder.vae.kl_divergence(
                        outputs['mu_g'],
                        outputs['logvar_g']
                    )
                    metrics['val_kl'] += kl_loss.item()

                batch_idx += 1  

        # Average metrics
        num_batches = len(dataloader)
        if num_reconstruction_batches > 0:
            metrics['val_reconstruction'] /= num_reconstruction_batches
        else:
            metrics['val_reconstruction'] = float('nan')

        # Average KL divergence over all batches
        if num_batches > 0:
            metrics['val_kl'] /= num_batches
        else:
            metrics['val_kl'] = float('nan')

        metrics['val_loss'] = metrics['val_reconstruction'] + metrics['val_kl']
        if self.use_wandb:
            wandb.log({
                'pretrain/epoch': epoch,
                **{f'pretrain/{k}': v for k, v in metrics.items()}
            })

        return metrics

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 100,
        save_path: Optional[str] = None,
        save_frequency: int = 10,
        checkpoint_every_n_epochs: Optional[int] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_min_delta: float = 0.001,
        resume_from: Optional[str] = None,
        gene_vocabulary: Optional[list] = None,
        gene_features: Optional[torch.Tensor] = None,
        gene_graph: Optional[torch.Tensor] = None,
        norm_stats: Optional[Dict[str, torch.Tensor]] = None
    ):
        """
        Full training loop for pretraining.

        Args:
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            num_epochs: Number of epochs to train
            save_path: Path to save checkpoints
            save_frequency: Save checkpoint every N epochs (for best model tracking)
            checkpoint_every_n_epochs: Save resumable checkpoint every N epochs (None to disable)
            early_stopping_patience: Stop if no improvement for N epochs (None to disable)
            early_stopping_min_delta: Minimum change to qualify as improvement
            resume_from: Path to checkpoint to resume from (None to start fresh)
            gene_vocabulary: Optional gene names for foundation model
            gene_features: Optional gene features to save with checkpoint
            gene_graph: Optional gene graph to save with checkpoint
            norm_stats: Optional normalization stats to save with checkpoint
        """
        # Resume from checkpoint if provided
        start_epoch = 1
        best_val_loss = float('inf')
        epochs_without_improvement = 0

        if resume_from is not None:
            print(f"Resuming from checkpoint: {resume_from}")
            checkpoint_data = self.load_checkpoint(resume_from)
            start_epoch = checkpoint_data['epoch'] + 1
            best_val_loss = checkpoint_data.get('best_val_loss', float('inf'))
            epochs_without_improvement = checkpoint_data.get('epochs_without_improvement', 0)
            print(f"Resuming from epoch {start_epoch}")
            print(f"Best val loss: {best_val_loss:.4f}")
            if early_stopping_patience:
                print(f"Epochs without improvement: {epochs_without_improvement}/{early_stopping_patience}")

        print("\nStarting Pretrain: Label-free Pretraining")
        print(f"Training for {num_epochs} epochs (starting from epoch {start_epoch})")
        print(f"Mask rate: {self.mask_rate}")
        print(f"Beta annealing over {self.beta_anneal_epochs} epochs")
        if checkpoint_every_n_epochs:
            print(f"Checkpointing every {checkpoint_every_n_epochs} epochs")
        if early_stopping_patience:
            print(f"Early stopping: patience={early_stopping_patience}, min_delta={early_stopping_min_delta}")

        for epoch in range(start_epoch, num_epochs + 1):
            # Training
            train_losses = self.train_epoch(train_dataloader, epoch, num_epochs)

            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - Loss: {train_losses['total']:.4f}, "
                  f"Recon: {train_losses['reconstruction']:.4f}, "
                  f"KL: {train_losses.get('kl_divergence', 0):.4f}")

            # Validation
            current_val_loss = None
            if val_dataloader is not None:
                val_metrics = self.validate(val_dataloader, epoch)
                current_val_loss = val_metrics['val_loss']
                print(f"Val - Loss: {current_val_loss:.4f}, "
                      f"Recon: {val_metrics['val_reconstruction']:.4f}")

                # Check for improvement (for best model and early stopping)
                improved = (best_val_loss - current_val_loss) > early_stopping_min_delta

                if improved:
                    # Save best model
                    best_val_loss = current_val_loss
                    epochs_without_improvement = 0
                    if save_path and self._is_main_process():
                        self.save_checkpoint(
                            f"{save_path}/pretrain_best.pth",
                            epoch,
                            val_metrics,
                            best_val_loss=best_val_loss,
                            epochs_without_improvement=epochs_without_improvement,
                            gene_vocabulary=gene_vocabulary,
                            gene_features=gene_features,
                            gene_graph=gene_graph,
                            norm_stats=norm_stats
                        )
                        print(f"  ✓ New best model saved (val_loss: {best_val_loss:.4f})")
                else:
                    epochs_without_improvement += 1
                    if early_stopping_patience:
                        print(f"  No improvement for {epochs_without_improvement} epochs (patience: {early_stopping_patience})")

                # Early stopping check
                if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
                    print(f"Early stopping triggered after {epoch} epochs")
                    print(f"No improvement for {epochs_without_improvement} epochs")
                    print(f"Best val loss: {best_val_loss:.4f}")
                    break
            if save_path and checkpoint_every_n_epochs and epoch % checkpoint_every_n_epochs == 0 and self._is_main_process():
                checkpoint_path = f"{save_path}/checkpoint_epoch_{epoch}.pth"
                self.save_checkpoint(
                    checkpoint_path,
                    epoch,
                    train_losses if current_val_loss is None else val_metrics,
                    best_val_loss=best_val_loss,
                    epochs_without_improvement=epochs_without_improvement,
                    gene_vocabulary=gene_vocabulary,
                    gene_features=gene_features,
                    gene_graph=gene_graph,
                    norm_stats=norm_stats
                )
                print(f"Checkpoint saved: {checkpoint_path}")
            if save_path and epoch % save_frequency == 0 and self._is_main_process():
                self.save_checkpoint(
                    f"{save_path}/pretrain_epoch_{epoch}.pth",
                    epoch,
                    train_losses,
                    best_val_loss=best_val_loss,
                    epochs_without_improvement=epochs_without_improvement,
                    gene_vocabulary=gene_vocabulary,
                    gene_features=gene_features,
                    gene_graph=gene_graph,
                    norm_stats=norm_stats
                )

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float],
        best_val_loss: Optional[float] = None,
        epochs_without_improvement: int = 0,
        gene_vocabulary: Optional[list] = None,
        gene_features: Optional[torch.Tensor] = None,
        gene_graph: Optional[torch.Tensor] = None,
        norm_stats: Optional[Dict[str, torch.Tensor]] = None
    ):
        """
        Save training checkpoint with optional vocabulary artifacts.

        Args:
            path: Path to save checkpoint
            epoch: Current epoch number
            metrics: Dictionary of metrics
            best_val_loss: Best validation loss so far (for resume)
            epochs_without_improvement: Counter for early stopping (for resume)
            gene_vocabulary: Optional list of gene names (for foundation model)
            gene_features: Optional gene feature matrix
            gene_graph: Optional gene graph edge index
            norm_stats: Optional normalization statistics {'mean', 'std'}
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self._get_model().state_dict(),  # Save unwrapped model
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'mask_rate': self.mask_rate,
            'beta_current': self._get_model().gene_encoder.vae.beta_current,
            'best_val_loss': best_val_loss if best_val_loss is not None else float('inf'),
            'epochs_without_improvement': epochs_without_improvement
        }
        if self.use_amp and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        if gene_vocabulary is not None:
            checkpoint['gene_vocabulary'] = gene_vocabulary
        if gene_features is not None:
            checkpoint['gene_features'] = gene_features
        if gene_graph is not None:
            checkpoint['gene_graph'] = gene_graph
        if norm_stats is not None:
            checkpoint['norm_stats'] = norm_stats
        if gene_features is not None and gene_graph is not None:
            with torch.no_grad():
                self.model.eval()
                device = next(self.model.parameters()).device
                gene_features_device = gene_features.to(device)
                gene_graph_device = gene_graph.to(device)
                _, mu_g, _, _ = self._get_model().gene_encoder(
                    gene_features_device,
                    gene_graph_device
                )

                checkpoint['gene_embeddings'] = mu_g.cpu()
                print(f"Computed frozen gene embeddings: {mu_g.shape}")

        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
        if gene_vocabulary is not None:
            print(f"Saved with gene vocabulary ({len(gene_vocabulary)} genes)")

    def load_checkpoint(self, path: str):
        """
        Load training checkpoint for resume.

        Returns:
            Dictionary containing epoch, metrics, best_val_loss, and epochs_without_improvement
        """
        checkpoint = torch.load(path, map_location='cpu')
        self._get_model().load_state_dict(checkpoint['model_state_dict'])  # Load to unwrapped model
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # Load scaler state for AMP (if available and enabled)
        if self.use_amp and self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Checkpoint loaded from {path}")

        # Return all state needed for resume
        return {
            'epoch': checkpoint['epoch'],
            'metrics': checkpoint.get('metrics', {}),
            'best_val_loss': checkpoint.get('best_val_loss', float('inf')),
            'epochs_without_improvement': checkpoint.get('epochs_without_improvement', 0)
        }

    def _batch_to_device(self, batch: Dict, device: torch.device) -> Dict:
        """Move batch to device."""
        return {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }