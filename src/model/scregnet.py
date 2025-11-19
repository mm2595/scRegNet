import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import warnings

from .gene_encoder import GeneEncoder
from .cell_encoder import CellEncoder
from .heads import ConditionalDecoder, StateConditionedGRN


class scRegNet(nn.Module):

    def __init__(
        self,
        gene_input_dim: int,
        gene_hidden_dim: int = 256,
        gene_latent_dim: int = 256,
        num_sage_layers: int = 4,
        num_attention_layers: int = 2,
        num_attention_heads: int = 8,
        sparse_top_k: Optional[int] = None,

        n_genes: int = None,
        cell_embedding_dim: int = 256,
        cell_hidden_dims: List[int] = [2048, 1024, 512, 256],
        n_protocols: int = 10,
        n_tissues: int = 50,
        n_species: int = 5,
        n_cell_types: Optional[int] = None,
        token_embed_dim: int = 16,

        decoder_rank: int = 32,

        grn_rank: int = 16,

        dropout: float = 0.1,
        use_batch_norm: bool = True,
        use_layer_norm: bool = True,
        use_gradient_checkpointing: bool = False
    ):
        super().__init__()

        self.gene_input_dim = gene_input_dim
        self.n_genes = n_genes or gene_input_dim
        self.gene_latent_dim = gene_latent_dim
        self.cell_embedding_dim = cell_embedding_dim

        self.model_parallel = False
        self.gene_device = None
        self.cell_device = None

        self.gene_encoder = GeneEncoder(
            input_dim=gene_input_dim,
            hidden_dim=gene_hidden_dim,
            latent_dim=gene_latent_dim,
            num_sage_layers=num_sage_layers,
            num_attention_layers=num_attention_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
            sparse_top_k=sparse_top_k,
            use_gradient_checkpointing=use_gradient_checkpointing
        )

        self.cell_encoder = CellEncoder(
            gene_dim=self.n_genes,
            embedding_dim=cell_embedding_dim,
            hidden_dims=cell_hidden_dims,
            n_protocols=n_protocols,
            n_tissues=n_tissues,
            n_species=n_species,
            n_cell_types=n_cell_types,
            token_embed_dim=token_embed_dim,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            use_gradient_checkpointing=use_gradient_checkpointing
        )

        self.conditional_decoder = ConditionalDecoder(
            gene_embedding_dim=gene_latent_dim,
            cell_embedding_dim=cell_embedding_dim,
            rank=decoder_rank,
            use_bias=False
        )

        self.grn_head = StateConditionedGRN(
            gene_embedding_dim=gene_latent_dim,
            cell_embedding_dim=cell_embedding_dim,
            rank=grn_rank,
            use_sigmoid=True
        )

        self.freeze_gene_encoder = False
        self.freeze_cell_encoder = False
        self.freeze_decoder = False
        self.freeze_grn_head = False

    def setup_model_parallel(self, gene_device: str = 'cuda:0', cell_device: str = 'cuda:1'):
        self.model_parallel = True
        self.gene_device = gene_device
        self.cell_device = cell_device

        self.gene_encoder = self.gene_encoder.to(gene_device)
        self.cell_encoder = self.cell_encoder.to(cell_device)
        self.conditional_decoder = self.conditional_decoder.to(cell_device)
        self.grn_head = self.grn_head.to(cell_device)

        print(f"Model parallelism enabled:")
        print(f"  Gene encoder → {gene_device}")
        print(f"  Cell encoder → {cell_device}")
        print(f"  Decoder → {cell_device}")
        print(f"  GRN head → {cell_device}")

    def forward(
        self,
        gene_features: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,

        frozen_gene_embeddings: Optional[torch.Tensor] = None,

        standardized_expression: Optional[torch.Tensor] = None,
        protocol_ids: Optional[torch.Tensor] = None,
        tissue_ids: Optional[torch.Tensor] = None,
        species_ids: Optional[torch.Tensor] = None,
        cell_type_ids: Optional[torch.Tensor] = None,

        cp10k: Optional[torch.Tensor] = None,
        log_expression: Optional[torch.Tensor] = None,

        masked_positions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        edge_indices: Optional[torch.Tensor] = None,
        return_components: bool = False,
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        outputs = {}

        if frozen_gene_embeddings is not None:
            mu_g = frozen_gene_embeddings
            z_g = mu_g
            logvar_g = None
            gene_aux = None

            if self.model_parallel:
                mu_g = mu_g.to(self.cell_device)
                z_g = z_g.to(self.cell_device)

            outputs['mu_g'] = mu_g
            outputs['z_g'] = z_g
            outputs['using_frozen_embeddings'] = True

        else:
            if gene_features is None or edge_index is None:
                raise ValueError(
                    "Must provide either frozen_gene_embeddings (Stage B/C) "
                    "or gene_features + edge_index (Stage A)"
                )

            if self.model_parallel:
                gene_features = gene_features.to(self.gene_device)
                edge_index = edge_index.to(self.gene_device)

            z_g, mu_g, logvar_g, gene_aux = self.gene_encoder(
                gene_features,
                edge_index,
                return_attention=return_components
            )

            if self.model_parallel:
                mu_g = mu_g.to(self.cell_device)
                z_g = z_g.to(self.cell_device)
                if logvar_g is not None:
                    logvar_g = logvar_g.to(self.cell_device)

            outputs['z_g'] = z_g
            outputs['mu_g'] = mu_g
            outputs['logvar_g'] = logvar_g
            outputs['using_frozen_embeddings'] = False

        if standardized_expression is None:
            if log_expression is not None:
                expression_input = log_expression
            elif cp10k is not None:
                expression_input = cp10k
            else:
                raise ValueError("Must provide either standardized_expression or cp10k/log_expression")
        else:
            expression_input = standardized_expression

        if self.model_parallel:
            expression_input = expression_input.to(self.cell_device)
            protocol_ids = protocol_ids.to(self.cell_device)
            tissue_ids = tissue_ids.to(self.cell_device)
            species_ids = species_ids.to(self.cell_device)
            if cell_type_ids is not None:
                cell_type_ids = cell_type_ids.to(self.cell_device)

        cell_output = self.cell_encoder(
            expression=expression_input,
            protocol_ids=protocol_ids,
            tissue_ids=tissue_ids,
            species_ids=species_ids,
            cell_type_ids=cell_type_ids,
            return_components=return_components
        )

        s_c = cell_output['s_c']
        outputs['s_c'] = s_c

        if 'prototype' in cell_output:
            outputs['cell_prototype'] = cell_output['prototype']
            outputs['cell_residual'] = cell_output['residual']

        if masked_positions is not None:
            cell_indices, gene_indices = masked_positions

            if self.model_parallel:
                cell_indices = cell_indices.to(self.cell_device)
                gene_indices = gene_indices.to(self.cell_device)

            reconstructions = self.conditional_decoder(
                z_g=mu_g,
                s_c=s_c,
                cell_indices=cell_indices,
                gene_indices=gene_indices
            )
            outputs['reconstructions'] = reconstructions

        if edge_indices is not None or masked_positions is None:
            if self.model_parallel and edge_indices is not None:
                edge_indices = edge_indices.to(self.cell_device)

            grn_output = self.grn_head(
                z_g=mu_g,
                s_c=s_c.mean(dim=0, keepdim=True) if s_c.size(0) > 1 else s_c,
                edge_indices=edge_indices,
                return_operator=return_components
            )

            outputs['edge_probs'] = grn_output['edge_probs']
            outputs['edge_logits'] = grn_output['edge_logits']

            if return_components and 'grn_operator' in grn_output:
                outputs['grn_operator'] = grn_output['grn_operator']

        if return_components:
            if gene_aux is not None:
                outputs['gene_aux'] = gene_aux
            if 'domain_embeds' in cell_output:
                outputs['domain_embeds'] = cell_output['domain_embeds']

        return outputs

    def compute_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        stage: str = 'A'
    ) -> Dict[str, torch.Tensor]:
        losses = {}

        if stage == 'A' or stage == 'pretrain':

            if 'reconstructions' in outputs and 'masked_values' in targets:
                recon_loss = F.mse_loss(
                    outputs['reconstructions'],
                    targets['masked_values']
                )
                losses['reconstruction'] = recon_loss

            if 'mu_g' in outputs and 'logvar_g' in outputs:
                kl_loss = self.gene_encoder.vae.kl_divergence(
                    outputs['mu_g'],
                    outputs['logvar_g']
                )
                losses['kl_divergence'] = kl_loss

            if 'mu_g' in outputs:
                var_reg = self.gene_encoder.vae.variance_regularization(
                    outputs['mu_g'],
                    weight=0.01
                )
                losses['variance_reg'] = var_reg

            if 'cell_residual' in outputs:
                center_loss = self.cell_encoder.center_loss(
                    outputs['cell_residual'],
                    weight=0.01
                )
                losses['center_loss'] = center_loss

        elif stage == 'B' or stage == 'supervised':

            if 'edge_probs' in outputs and 'edge_labels' in targets:
                edge_loss = F.binary_cross_entropy(
                    outputs['edge_probs'],
                    targets['edge_labels'].float(),
                    reduction='mean'
                )
                losses['edge_loss'] = edge_loss

            if not self.freeze_decoder and 'reconstructions' in outputs:
                if 'masked_values' in targets:
                    consistency_loss = F.mse_loss(
                        outputs['reconstructions'],
                        targets['masked_values']
                    )
                    losses['consistency'] = 0.1 * consistency_loss

        else:
            raise ValueError(f"Unknown training stage: {stage}")

        losses['total'] = sum(losses.values())

        return losses

    def freeze_components(self, stage: str):
        if stage == 'A' or stage == 'pretrain':
            self._set_requires_grad(self.gene_encoder, True)
            self._set_requires_grad(self.cell_encoder, True)
            self._set_requires_grad(self.conditional_decoder, True)
            self._set_requires_grad(self.grn_head, False)

        elif stage == 'B' or stage == 'supervised':
            self._set_requires_grad(self.gene_encoder, False)
            self._set_requires_grad(self.cell_encoder, False)
            self._set_requires_grad(self.conditional_decoder, False)
            self._set_requires_grad(self.grn_head, True)

        elif stage == 'B_S1':
            self._set_requires_grad(self.gene_encoder, False)
            self._set_requires_grad(self.cell_encoder, True)
            self._set_requires_grad(self.conditional_decoder, False)
            self._set_requires_grad(self.grn_head, True)

        elif stage == 'finetune_unlabeled':
            self._set_requires_grad(self.gene_encoder, False)
            self._set_requires_grad(self.cell_encoder, True)
            self._set_requires_grad(self.conditional_decoder, False)
            self._set_requires_grad(self.grn_head, False)

        elif stage == 'finetune_fewshot':
            self._set_requires_grad(self.gene_encoder, False)
            self._set_requires_grad(self.cell_encoder, True)
            self._set_requires_grad(self.conditional_decoder, False)
            self._set_requires_grad(self.grn_head, True)

    def _set_requires_grad(self, module: nn.Module, requires_grad: bool):
        for param in module.parameters():
            param.requires_grad = requires_grad

    def get_gene_embeddings(
        self,
        gene_features: torch.Tensor,
        edge_index: torch.Tensor,
        deterministic: bool = True
    ) -> torch.Tensor:
        with torch.no_grad():
            z_g, mu_g, _, _ = self.gene_encoder(gene_features, edge_index)
            return mu_g if deterministic else z_g

    def get_cell_embeddings(
        self,
        cp10k: torch.Tensor,
        log_expression: torch.Tensor,
        protocol_ids: torch.Tensor,
        tissue_ids: torch.Tensor,
        species_ids: torch.Tensor,
        cell_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with torch.no_grad():
            output = self.cell_encoder(
                cp10k, log_expression,
                protocol_ids, tissue_ids,
                species_ids,
                cell_type_ids
            )
            return output['s_c']

    def predict_grn(
        self,
        gene_features: torch.Tensor,
        edge_index: torch.Tensor,
        cp10k: torch.Tensor,
        log_expression: torch.Tensor,
        protocol_ids: torch.Tensor,
        tissue_ids: torch.Tensor,
        species_ids: torch.Tensor,
        cell_type_ids: Optional[torch.Tensor] = None,
        threshold: float = 0.5
    ) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.forward(
                gene_features=gene_features,
                edge_index=edge_index,
                cp10k=cp10k,
                log_expression=log_expression,
                protocol_ids=protocol_ids,
                tissue_ids=tissue_ids,
                species_ids=species_ids,
                cell_type_ids=cell_type_ids
            )

            edge_probs = outputs['edge_probs']
            return (edge_probs > threshold).float()

    def load_pretrained_weights(
        self,
        checkpoint_path: str,
        strict: bool = False,
        verbose: bool = True
    ):
        import torch
        import os

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        if verbose:
            print(f"\nLoading pretrained weights from {checkpoint_path}...")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'model_state_dict' not in checkpoint:
            raise KeyError("Checkpoint missing 'model_state_dict'")

        current_state = self.state_dict()
        checkpoint_state = checkpoint['model_state_dict']

        compatible_state = {}
        size_mismatches = []

        for key, value in checkpoint_state.items():
            if key in current_state:
                if current_state[key].shape == value.shape:
                    compatible_state[key] = value
                else:
                    size_mismatches.append(
                        f"{key}: checkpoint {tuple(value.shape)} vs current {tuple(current_state[key].shape)}"
                    )

        incompatible = self.load_state_dict(compatible_state, strict=strict)

        missing_keys = incompatible.missing_keys if hasattr(incompatible, 'missing_keys') else []
        unexpected_keys = incompatible.unexpected_keys if hasattr(incompatible, 'unexpected_keys') else []

        metadata_missing = [k for k in missing_keys if any(x in k for x in ['embed.weight', 'embed.bias'])]
        other_missing = [k for k in missing_keys if k not in metadata_missing]

        metadata_unexpected = [k for k in unexpected_keys if any(x in k for x in ['embed.weight', 'embed.bias'])]
        other_unexpected = [k for k in unexpected_keys if k not in metadata_unexpected]

        if verbose:
            print(f"  ✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
            print(f"  ✓ Loaded {len(compatible_state)}/{len(checkpoint_state)} parameters")

            if size_mismatches:
                print(f"\n  ℹ Size mismatches (skipped, will be randomly initialized):")
                for mismatch in size_mismatches[:5]:
                    print(f"    - {mismatch}")
                if len(size_mismatches) > 5:
                    print(f"    ... and {len(size_mismatches) - 5} more")

            if metadata_missing:
                print(f"\n  ℹ Metadata embeddings initialized (not in checkpoint):")
                for key in metadata_missing[:5]:
                    print(f"    - {key}")
                if len(metadata_missing) > 5:
                    print(f"    ... and {len(metadata_missing) - 5} more")

            if metadata_unexpected:
                print(f"\n  ℹ Metadata embeddings skipped (not in current model):")
                for key in metadata_unexpected[:5]:
                    print(f"    - {key}")
                if len(metadata_unexpected) > 5:
                    print(f"    ... and {len(metadata_unexpected) - 5} more")

            if other_missing:
                print(f"\n  ⚠ WARNING: Non-metadata parameters missing:")
                for key in other_missing[:5]:
                    print(f"    - {key}")
                if len(other_missing) > 5:
                    print(f"    ... and {len(other_missing) - 5} more")

            if other_unexpected:
                print(f"\n  ⚠ WARNING: Non-metadata parameters unexpected:")
                for key in other_unexpected[:5]:
                    print(f"    - {key}")
                if len(other_unexpected) > 5:
                    print(f"    ... and {len(other_unexpected) - 5} more")

        return {
            'size_mismatches': size_mismatches,
            'metadata_missing': metadata_missing,
            'metadata_unexpected': metadata_unexpected,
            'other_missing': other_missing,
            'other_unexpected': other_unexpected,
            'checkpoint_epoch': checkpoint.get('epoch', None),
            'checkpoint_metrics': checkpoint.get('metrics', {}),
            'loaded_params': len(compatible_state),
            'total_params': len(checkpoint_state)
        }
