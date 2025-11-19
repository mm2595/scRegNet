"""
GraphSAGE layer implementation for scRegNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from typing import Optional


class PairNorm(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        col_mean = x.mean(dim=0, keepdim=True)
        x = x - col_mean

        rownorm_mean = (1e-6 + x.pow(2).sum(dim=1, keepdim=True)).sqrt().mean()
        x = self.scale * x / (1e-6 + rownorm_mean)

        return x


class SAGEConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        aggregator_type: str = 'mean',
        activation: Optional[nn.Module] = None,
        use_attention: bool = True
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aggregator_type = aggregator_type
        self.use_attention = use_attention
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(in_channels, in_channels // 2),
                nn.ReLU(),
                nn.Linear(in_channels // 2, 1),
                nn.Sigmoid()
            )

        self.transform = nn.Sequential(
            nn.Linear(2 * in_channels, out_channels),
            nn.LayerNorm(out_channels)
        )

        if in_channels != out_channels:
            self.residual = nn.Linear(in_channels, out_channels)
        else:
            self.residual = nn.Identity()

        self.activation = activation or nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of GraphSAGE convolution.

        Args:
            x: Node features (N, in_channels)
            edge_index: Graph edges (2, E)

        Returns:
            Updated node features (N, out_channels)
        """
        row, col = edge_index[0], edge_index[1]

        if self.aggregator_type == 'mean':
            neighbor_feats = scatter_mean(x[col], row, dim=0, dim_size=x.size(0))
        elif self.aggregator_type == 'max':
            neighbor_feats = scatter_max(x[col], row, dim=0, dim_size=x.size(0))[0]
        else:
            neighbor_feats = scatter_mean(x[col], row, dim=0, dim_size=x.size(0))
        if self.use_attention:
            attention_weights = self.attention(neighbor_feats)
            neighbor_feats = attention_weights * neighbor_feats

        concat_feats = torch.cat([x, neighbor_feats], dim=-1)
        out = self.transform(concat_feats)
        out = out + self.residual(x)
        out = self.activation(out)

        return out


class GraphSAGE(nn.Module):
    """
    Multi-layer GraphSAGE model with PairNorm regularization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        aggregator_type: str = 'mean',
        use_attention: bool = True
    ):
        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        in_dim = input_dim
        for i in range(num_layers):
            self.convs.append(
                SAGEConv(
                    in_channels=in_dim,
                    out_channels=hidden_dim,
                    aggregator_type=aggregator_type,
                    use_attention=use_attention
                )
            )
            self.norms.append(PairNorm())
            in_dim = hidden_dim

        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through multi-layer GraphSAGE.

        Args:
            x: Node features (N, input_dim)
            edge_index: Graph edges (2, E)

        Returns:
            Node embeddings (N, hidden_dim)
        """
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            if i < self.num_layers - 1:
                x = self.dropout_layer(x)
            x = norm(x)

        return x