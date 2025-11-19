import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Union
import os
from pathlib import Path

from .pretrain import PretrainTrainer
from .finetune import FinetuneTrainer
from .adapt import AdaptTrainer


class scRegNetTrainer:

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict] = None,
        device: Optional[torch.device] = None,
        use_wandb: bool = False,
        checkpoint_dir: str = './checkpoints'
    ):
        self.model = model
        self.config = config or {}
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_wandb = use_wandb
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.model = self.model.to(self.device)

        self.pretrain_trainer = None
        self.finetune_trainer = None
        self.adapt_trainer = None

        print(f"scRegNetTrainer initialized")
        print(f"Device: {self.device}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")

    def pretrain(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 100,
        mask_rate: float = 0.15,
        learning_rate: float = 1e-3,
        **kwargs
    ):
        print("\n" + "="*60)
        print("PRETRAIN STAGE: Label-free pretraining")
        print("="*60)

        self.pretrain_trainer = PretrainTrainer(
            model=self.model,
            mask_rate=mask_rate,
            learning_rate=learning_rate,
            use_wandb=self.use_wandb,
            **kwargs
        )

        save_path = self.checkpoint_dir / 'pretrain'
        save_path.mkdir(exist_ok=True)

        self.pretrain_trainer.train(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            num_epochs=num_epochs,
            save_path=str(save_path),
            save_frequency=10
        )

        print("Pretraining completed successfully!")
        return self.pretrain_trainer

    def finetune(
        self,
        train_dataloader: DataLoader,
        train_edge_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        val_edge_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 50,
        mode: str = 'S0',
        learning_rate: float = 1e-3,
        pretrained_checkpoint: Optional[str] = None,
        **kwargs
    ):
        print("\n" + "="*60)
        print(f"FINETUNE STAGE: Supervised edge training (Mode {mode})")
        print("="*60)

        if pretrained_checkpoint:
            self.load_checkpoint(pretrained_checkpoint)
            print(f"Loaded pretrained checkpoint from {pretrained_checkpoint}")

        self.finetune_trainer = FinetuneTrainer(
            model=self.model,
            mode=mode,
            learning_rate=learning_rate,
            use_wandb=self.use_wandb,
            **kwargs
        )

        save_path = self.checkpoint_dir / 'finetune'
        save_path.mkdir(exist_ok=True)

        self.finetune_trainer.train(
            train_dataloader=train_dataloader,
            train_edge_dataloader=train_edge_dataloader,
            val_dataloader=val_dataloader,
            val_edge_dataloader=val_edge_dataloader,
            num_epochs=num_epochs,
            save_path=str(save_path),
            save_frequency=10
        )

        print("Fine-tuning completed successfully!")
        return self.finetune_trainer

    def adapt(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        edge_dataloader: Optional[DataLoader] = None,
        val_edge_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 20,
        mode: str = 'FT-U',
        learning_rate: float = 1e-4,
        finetuned_checkpoint: Optional[str] = None,
        **kwargs
    ):
        print("\n" + "="*60)
        print(f"ADAPT STAGE: Domain adaptation (Mode {mode})")
        print("="*60)

        if finetuned_checkpoint:
            self.load_checkpoint(finetuned_checkpoint)
            print(f"Loaded fine-tuned checkpoint from {finetuned_checkpoint}")

        self.adapt_trainer = AdaptTrainer(
            model=self.model,
            mode=mode,
            learning_rate=learning_rate,
            use_wandb=self.use_wandb,
            **kwargs
        )

        save_path = self.checkpoint_dir / 'adapt'
        save_path.mkdir(exist_ok=True)

        self.adapt_trainer.adapt(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            edge_dataloader=edge_dataloader,
            val_edge_dataloader=val_edge_dataloader,
            num_epochs=num_epochs,
            save_path=str(save_path),
            save_frequency=5
        )

        print("Adaptation completed successfully!")
        return self.adapt_trainer

    def full_pipeline(
        self,
        pretrain_data: Dict[str, DataLoader],
        finetune_data: Dict[str, DataLoader],
        adapt_data: Optional[Dict[str, DataLoader]] = None,
        pretrain_epochs: int = 100,
        finetune_epochs: int = 50,
        adapt_epochs: int = 20,
        finetune_mode: str = 'S0',
        adapt_mode: str = 'FT-U'
    ):
        print("\n" + "="*60)
        print("FULL TRAINING PIPELINE")
        print("="*60)

        self.pretrain(
            train_dataloader=pretrain_data['train'],
            val_dataloader=pretrain_data.get('val'),
            num_epochs=pretrain_epochs
        )

        pretrain_checkpoint = self.checkpoint_dir / 'pretrain' / 'final.pth'
        self.save_checkpoint(str(pretrain_checkpoint))

        self.finetune(
            train_dataloader=finetune_data['train'],
            train_edge_dataloader=finetune_data['train_edges'],
            val_dataloader=finetune_data.get('val'),
            val_edge_dataloader=finetune_data.get('val_edges'),
            num_epochs=finetune_epochs,
            mode=finetune_mode,
            pretrained_checkpoint=str(pretrain_checkpoint)
        )

        finetune_checkpoint = self.checkpoint_dir / 'finetune' / 'final.pth'
        self.save_checkpoint(str(finetune_checkpoint))

        if adapt_data is not None:
            self.adapt(
                train_dataloader=adapt_data['train'],
                val_dataloader=adapt_data.get('val'),
                edge_dataloader=adapt_data.get('edges'),
                val_edge_dataloader=adapt_data.get('val_edges'),
                num_epochs=adapt_epochs,
                mode=adapt_mode,
                finetuned_checkpoint=str(finetune_checkpoint)
            )

            adapt_checkpoint = self.checkpoint_dir / 'adapt' / 'final.pth'
            self.save_checkpoint(str(adapt_checkpoint))

        print("\n" + "="*60)
        print("FULL PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)

        return self.model

    def save_checkpoint(self, path: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config
        }, path)
        print(f"Model checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'config' in checkpoint:
            self.config.update(checkpoint['config'])
        self.model = self.model.to(self.device)
        print(f"Model checkpoint loaded from {path}")

    def evaluate(
        self,
        dataloader: DataLoader,
        edge_dataloader: Optional[DataLoader] = None
    ) -> Dict[str, float]:
        self.model.eval()
        metrics = {}

        with torch.no_grad():
            total_recon_loss = 0
            for batch in dataloader:
                batch = self._batch_to_device(batch)

                mask_rate = 0.15
                mask = torch.rand_like(batch['standardized_expression']) < mask_rate
                cell_idx, gene_idx = torch.where(mask)
                masked_values = batch['standardized_expression'][mask]

                if len(cell_idx) > 0:
                    outputs = self.model(
                        gene_features=batch['gene_features'],
                        edge_index=batch['edge_index'],
                        cp10k=batch['cp10k'],
                        log_expression=batch['log_expression'],
                        protocol_ids=batch['protocol_ids'],
                        tissue_ids=batch['tissue_ids'],
                        species_ids=batch['species_ids'],
                        cell_type_ids=batch.get('cell_type_ids'),
                        masked_positions=(cell_idx, gene_idx)
                    )

                    if 'reconstructions' in outputs:
                        recon_loss = torch.nn.functional.mse_loss(
                            outputs['reconstructions'],
                            masked_values
                        )
                        total_recon_loss += recon_loss.item()

            metrics['reconstruction_loss'] = total_recon_loss / len(dataloader)

            if edge_dataloader is not None:
                from sklearn.metrics import roc_auc_score, average_precision_score

                all_preds = []
                all_labels = []

                for batch_idx, (cell_batch, edge_batch) in enumerate(
                    zip(dataloader, edge_dataloader)
                ):
                    cell_batch = self._batch_to_device(cell_batch)
                    edge_indices = edge_batch['edge_indices'].to(self.device)
                    edge_labels = edge_batch['edge_labels'].to(self.device)

                    outputs = self.model(
                        gene_features=cell_batch['gene_features'],
                        edge_index=cell_batch['edge_index'],
                        cp10k=cell_batch['cp10k'],
                        log_expression=cell_batch['log_expression'],
                        protocol_ids=cell_batch['protocol_ids'],
                        tissue_ids=cell_batch['tissue_ids'],
                        species_ids=cell_batch['species_ids'],
                        cell_type_ids=cell_batch.get('cell_type_ids'),
                        edge_indices=edge_indices
                    )

                    preds = outputs['edge_probs'].squeeze().cpu().numpy()
                    labels = edge_labels.cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(labels)

                all_preds = np.array(all_preds)
                all_labels = np.array(all_labels)

                metrics['edge_accuracy'] = ((all_preds > 0.5) == all_labels).mean()
                if len(np.unique(all_labels)) > 1:
                    metrics['edge_auroc'] = roc_auc_score(all_labels, all_preds)
                    metrics['edge_auprc'] = average_precision_score(all_labels, all_preds)

        return metrics

    def _batch_to_device(self, batch: Dict) -> Dict:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
