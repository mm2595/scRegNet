"""
Sparse Attention layer implementation for scRegNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class SparseAttention(nn.Module):
    """
    Multi-head sparse self attention for gene-gene relationships.
    Optionally uses top-k sparsity to focus on most relevant connections.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        top_k: Optional[int] = None,
        temperature: float = 1.0
    ):
        super().__init__()

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.top_k = top_k
        self.temperature = temperature
        self.scale = math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(input_dim, hidden_dim)
        self.k_proj = nn.Linear(input_dim, hidden_dim)
        self.v_proj = nn.Linear(input_dim, hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for module in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of sparse attention.

        Args:
            x: Input features (N, input_dim)
            mask: Optional attention mask (N, N)

        Returns:
            out: Output features (N, hidden_dim)
            attn_weights: Attention weights (N, N) averaged across heads
        """
        N = x.size(0)
        Q = self.q_proj(x)  # (N, hidden_dim)
        K = self.k_proj(x)  # (N, hidden_dim)
        V = self.v_proj(x)  # (N, hidden_dim)

        Q = Q.view(N, self.num_heads, self.head_dim).transpose(0, 1)  # (heads, N, head_dim)
        K = K.view(N, self.num_heads, self.head_dim).transpose(0, 1)  # (heads, N, head_dim)
        V = V.view(N, self.num_heads, self.head_dim).transpose(0, 1)  # (heads, N, head_dim)

        if self.top_k is not None and self.top_k < N and N > 1000:
            out, attn_weights_avg = self._chunked_topk_attention(Q, K, V, mask)
        else:
            scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (heads, N, N)
            scores = scores / self.temperature

            if mask is not None:
                scores = scores.masked_fill(mask.unsqueeze(0) == 0, -1e9)

            if self.top_k is not None and self.top_k < N:
                topk_scores, topk_indices = torch.topk(scores, self.top_k, dim=-1)

                sparse_mask = torch.zeros_like(scores).scatter_(
                    -1, topk_indices, torch.ones_like(topk_scores)
                )
                scores = scores.masked_fill(sparse_mask == 0, -1e9)

            attn_weights = F.softmax(scores, dim=-1)  
            attn_weights = self.attn_dropout(attn_weights)

            out = torch.matmul(attn_weights, V)  # (heads, N, head_dim)

            attn_weights_avg = attn_weights.mean(dim=0)  # (N, N)

        out = out.transpose(0, 1).contiguous().view(N, self.hidden_dim)  # (N, hidden_dim)
        out = self.out_proj(out)
        out = self.proj_dropout(out)
        out = self.layer_norm(out)

        return out, attn_weights_avg

    def _chunked_topk_attention(
        self,
        Q: torch.Tensor,  # (heads, N, head_dim)
        K: torch.Tensor,  # (heads, N, head_dim)
        V: torch.Tensor,  # (heads, N, head_dim)
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Top-k attention using chunked computation.
        """
        num_heads, N, head_dim = Q.shape
        chunk_size = min(64, N)  
        out = torch.zeros_like(Q)  # (heads, N, head_dim)
        attn_indices_list = []
        attn_values_list = []

        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            Q_chunk = Q[:, i:end_i, :]  # (heads, chunk_size, head_dim)
            scores_chunk = torch.matmul(Q_chunk, K.transpose(-2, -1)) / self.scale
            scores_chunk = scores_chunk / self.temperature

            if mask is not None:
                mask_chunk = mask[i:end_i, :]  # (chunk_size, N)
                scores_chunk = scores_chunk.masked_fill(mask_chunk.unsqueeze(0) == 0, -1e9)

            topk_scores, topk_indices = torch.topk(scores_chunk, self.top_k, dim=-1)
            attn_weights_chunk = F.softmax(topk_scores, dim=-1)  # (heads, chunk_size, top_k)
            attn_weights_chunk = self.attn_dropout(attn_weights_chunk)

            topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            V_expanded = V.unsqueeze(1).expand(-1, end_i - i, -1, -1)  # (heads, chunk_size, N, head_dim)
            V_topk = torch.gather(V_expanded, 2, topk_indices_expanded)  # (heads, chunk_size, top_k, head_dim)

            out_chunk = torch.sum(attn_weights_chunk.unsqueeze(-1) * V_topk, dim=2)  # (heads, chunk_size, head_dim)
            out[:, i:end_i, :] = out_chunk

            attn_weights_avg_chunk = attn_weights_chunk.mean(dim=0)  # (chunk_size, top_k)
            attn_indices_list.append(topk_indices[0])  
            attn_values_list.append(attn_weights_avg_chunk)

        attn_weights_sparse = torch.zeros(N, N, device=Q.device, dtype=Q.dtype)
        for i, (indices, values) in enumerate(zip(attn_indices_list, attn_values_list)):
            start_i = i * chunk_size
            end_i = min(start_i + chunk_size, N)
            for j, (idx_row, val_row) in enumerate(zip(indices, values)):
                attn_weights_sparse[start_i + j, idx_row] = val_row.to(attn_weights_sparse.dtype)

        return out, attn_weights_sparse

    def get_attention_entropy(
        self,
        attn_weights: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute entropy of attention weights for diversity analysis.

        Args:
            attn_weights: Attention weights (N, N)

        Returns:
            Mean entropy across rows
        """
        eps = 1e-9
        entropy = -(attn_weights * torch.log(attn_weights + eps)).sum(dim=-1)
        return entropy.mean()