import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from torch.utils.checkpoint import checkpoint

from .layers.graphsage import GraphSAGE
from .layers.attention import SparseAttention
from .layers.vae import VAE


class GeneEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        num_sage_layers: int = 4,
        num_attention_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        sparse_top_k: Optional[int] = None,
        use_gradient_checkpointing: bool = False
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.graphsage = GraphSAGE(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_sage_layers,
            dropout=dropout
        )

        self.attention_layers = nn.ModuleList([
            SparseAttention(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                top_k=sparse_top_k
            )
            for i in range(num_attention_layers)
        ])
        self.num_attention_layers = num_attention_layers

        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.vae = VAE(
            input_dim=hidden_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim * 2
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        x_proj = self.input_projection(x)

        if self.use_gradient_checkpointing and self.training:
            h_sage = checkpoint(self.graphsage, x_proj, edge_index, use_reentrant=False)
        else:
            h_sage = self.graphsage(x_proj, edge_index)

        h_attn = x_proj
        attn_weights_list = []
        for i, attn_layer in enumerate(self.attention_layers):
            if self.use_gradient_checkpointing and self.training:
                h_attn, attn_weights = checkpoint(attn_layer, h_attn, use_reentrant=False)
            else:
                h_attn, attn_weights = attn_layer(h_attn)
            if return_attention:
                attn_weights_list.append(attn_weights)

        concat = torch.cat([h_sage, h_attn], dim=-1)
        gate = self.gate_network(concat)
        h_fused = gate * h_sage + (1 - gate) * h_attn
        h_fused = self.fusion_norm(h_fused)

        z_g, mu, logvar = self.vae.encode(h_fused)

        aux = {
            'gate_values': gate.mean().item(),
            'sage_features': h_sage,
            'attn_features': h_attn,
            'fused_features': h_fused
        }

        if return_attention:
            aux['attention_weights'] = attn_weights_list

        return z_g, mu, logvar, aux

    def get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        deterministic: bool = True
    ) -> torch.Tensor:
        z_g, mu, logvar, _ = self.forward(x, edge_index)
        return mu if deterministic else z_g
