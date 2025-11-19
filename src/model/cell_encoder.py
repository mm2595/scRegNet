import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List
from torch.utils.checkpoint import checkpoint


class CellEncoder(nn.Module):
    """
    Cell Encoder that processes cell specific information to produce
    cell state embeddings s_c.

    Architecture:
    cp10k + log expression + domain tokens + [optional annotations] → MLP → s_c
    """

    def __init__(
        self,
        gene_dim: int,  # Number of genes
        embedding_dim: int,  # Output embedding dimension
        hidden_dims: List[int] = [256],  
        n_protocols: int = 10,
        n_tissues: int = 50,
        n_species: int = 5,
        n_cell_types: Optional[int] = None,
        token_embed_dim: int = 16,
        dropout: float = 0.1,
        use_batch_norm: bool = False,  
        use_layer_norm: bool = True,
        use_gradient_checkpointing: bool = False
    ):
        super().__init__()

        self.gene_dim = gene_dim
        self.embedding_dim = embedding_dim
        self.token_embed_dim = token_embed_dim
        self.n_cell_types = n_cell_types
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.protocol_embed = nn.Embedding(n_protocols, token_embed_dim)
        self.tissue_embed = nn.Embedding(n_tissues, token_embed_dim)
        self.species_embed = nn.Embedding(n_species, token_embed_dim)

        if n_cell_types is not None:
            self.cell_type_embed = nn.Embedding(n_cell_types, embedding_dim)

        mlp_input_dim = gene_dim + 3 * token_embed_dim
        self.mlp_layers = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        in_dim = mlp_input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            self.mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            if in_dim != hidden_dim:
                self.residual_projections.append(nn.Linear(in_dim, hidden_dim))
            else:
                self.residual_projections.append(nn.Identity())

            # Normalization
            if use_layer_norm:
                self.layer_norms.append(nn.LayerNorm(hidden_dim))
            else:
                self.layer_norms.append(nn.Identity())

            in_dim = hidden_dim

        # Final projection to embedding dimension
        self.final_proj = nn.Linear(in_dim, embedding_dim)

        if use_layer_norm:
            self.final_norm = nn.LayerNorm(embedding_dim)
        else:
            self.final_norm = nn.Identity()

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

        if n_cell_types is not None:
            self.residual_mlp = nn.Sequential(
                nn.Linear(mlp_input_dim, hidden_dims[-1]),
                nn.LayerNorm(hidden_dims[-1]),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dims[-1], embedding_dim),
                nn.LayerNorm(embedding_dim)
            )

        self._init_weights()

    def _init_weights(self):
        for embed in [self.protocol_embed, self.tissue_embed,
                     self.species_embed]:
            nn.init.normal_(embed.weight, std=0.02)

        if hasattr(self, 'cell_type_embed'):
            nn.init.normal_(self.cell_type_embed.weight, std=0.02)
        for mlp_layer in self.mlp_layers:
            nn.init.xavier_uniform_(mlp_layer.weight)
            if mlp_layer.bias is not None:
                nn.init.zeros_(mlp_layer.bias)

        for residual_proj in self.residual_projections:
            if isinstance(residual_proj, nn.Linear):
                nn.init.xavier_uniform_(residual_proj.weight, gain=0.1)
                if residual_proj.bias is not None:
                    nn.init.zeros_(residual_proj.bias)

        nn.init.xavier_uniform_(self.final_proj.weight)
        if self.final_proj.bias is not None:
            nn.init.zeros_(self.final_proj.bias)

        if hasattr(self, 'residual_mlp'):
            for module in self.residual_mlp.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight, gain=0.1)  
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(
        self,
        expression: torch.Tensor,  
        protocol_ids: torch.Tensor,
        tissue_ids: torch.Tensor,
        species_ids: torch.Tensor,
        cell_type_ids: Optional[torch.Tensor] = None,
        return_components: bool = False,
        cp10k: Optional[torch.Tensor] = None,
        log_expression: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through Cell Encoder.

        Args:
            expression: Standardized expression (z-scored log1p(cp10k)) (batch_size, gene_dim)
            protocol_ids: Protocol indices (batch_size,)
            tissue_ids: Tissue/cell line indices (batch_size,)
            species_ids: Species indices (batch_size,)
            cell_type_ids: Optional cell type indices (batch_size,)
            return_components: Whether to return intermediate components
            cp10k: DEPRECATED - kept for backward compatibility
            log_expression: DEPRECATED - kept for backward compatibility

        Returns:
            Dictionary containing:
                - 's_c': Cell state embeddings (batch_size, embedding_dim)
                - 'prototype': Cell type prototype if applicable
                - 'residual': Within-type variation if applicable
                - 'domain_embeds': Domain token embeddings if requested
        """
        if cp10k is not None or log_expression is not None:
            import warnings
            warnings.warn("cp10k and log_expression params are deprecated. Use standardized_expression instead.", DeprecationWarning)
            if expression is None:
                expression = log_expression if log_expression is not None else cp10k

        batch_size = expression.size(0)

        protocol_emb = self.protocol_embed(protocol_ids)  # (batch_size, token_embed_dim)
        tissue_emb = self.tissue_embed(tissue_ids)
        species_emb = self.species_embed(species_ids)

        features = torch.cat([
            expression,  
            protocol_emb,
            tissue_emb,
            species_emb
        ], dim=-1)  # (batch_size, mlp_input_dim)

        h = features
        for mlp_layer, residual_proj, layer_norm in zip(
            self.mlp_layers, self.residual_projections, self.layer_norms
        ):
            if self.use_gradient_checkpointing and self.training:
                def mlp_block(x):
                    out = mlp_layer(x)
                    out = layer_norm(out)
                    out = self.activation(out)
                    out = self.dropout(out)
                    return out + residual_proj(x)
                h = checkpoint(mlp_block, h, use_reentrant=False)
            else:
                # Compute layer output
                h_out = mlp_layer(h)
                h_out = layer_norm(h_out)
                h_out = self.activation(h_out)
                h_out = self.dropout(h_out)
                # Add residual connection
                h = h_out + residual_proj(h)

        # Final projection
        s_c = self.final_proj(h)
        s_c = self.final_norm(s_c)

        if self.n_cell_types is not None and cell_type_ids is not None:
            prototype = self.cell_type_embed(cell_type_ids)  # (batch_size, embedding_dim)
            residual = self.residual_mlp(features)  # (batch_size, embedding_dim)
            residual = torch.tanh(residual) * 0.1  # Scale down residual

            s_c = s_c + prototype + residual

            output = {
                's_c': s_c,
                'prototype': prototype,
                'residual': residual
            }
        else:
            output = {'s_c': s_c}
        output['s_c'] = torch.clamp(output['s_c'], min=-10.0, max=10.0)
        if torch.isnan(output['s_c']).any() or torch.isinf(output['s_c']).any():
            raise ValueError(f"Cell encoder produced NaN/Inf! NaN: {torch.isnan(output['s_c']).sum()}, Inf: {torch.isinf(output['s_c']).sum()}")
        if output['s_c'].abs().max() > 10.1:
            raise ValueError(f"Clamping failed! Max: {output['s_c'].abs().max().item()}")
        if return_components:
            output['domain_embeds'] = {
                'protocol': protocol_emb,
                'tissue': tissue_emb,
                'species': species_emb
            }

        return output

    def get_prototype(
        self,
        cell_type_id: int
    ) -> torch.Tensor:
        if self.n_cell_types is None:
            raise ValueError("Cell type embeddings not configured")

        return self.cell_type_embed.weight[cell_type_id]

    def center_loss(
        self,
        residuals: torch.Tensor,
        weight: float = 0.01
    ) -> torch.Tensor:
        return weight * torch.mean(torch.norm(residuals, p=2, dim=1))