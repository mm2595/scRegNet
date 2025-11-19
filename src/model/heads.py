import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import math


class ConditionalDecoder(nn.Module):

    def __init__(
        self,
        gene_embedding_dim: int,
        cell_embedding_dim: int,
        rank: int = 32,
        use_bias: bool = True
    ):
        super().__init__()

        self.gene_embedding_dim = gene_embedding_dim
        self.cell_embedding_dim = cell_embedding_dim
        self.rank = rank

        self.U = nn.Parameter(torch.randn(gene_embedding_dim, rank))
        self.V = nn.Parameter(torch.randn(cell_embedding_dim, rank))

        self.a = nn.Parameter(torch.randn(rank))

        if use_bias:
            self.b = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter('b', None)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)

        nn.init.normal_(self.a, std=1.0 / math.sqrt(self.rank))

        if self.b is not None:
            nn.init.zeros_(self.b)

    def forward(
        self,
        z_g: torch.Tensor,
        s_c: torch.Tensor,
        cell_indices: Optional[torch.Tensor] = None,
        gene_indices: Optional[torch.Tensor] = None,
        debug: bool = False
    ) -> torch.Tensor:
        phi_g = torch.matmul(z_g, self.U)
        psi_c = torch.matmul(s_c, self.V)

        if debug:
            print(f"\n[DECODER DEBUG]")
            print(f"  z_g: shape={z_g.shape}, min={z_g.min().item():.4f}, max={z_g.max().item():.4f}, mean={z_g.mean().item():.4f}")
            print(f"  s_c: shape={s_c.shape}, min={s_c.min().item():.4f}, max={s_c.max().item():.4f}, mean={s_c.mean().item():.4f}")
            print(f"  U: min={self.U.min().item():.4f}, max={self.U.max().item():.4f}, norm={torch.norm(self.U).item():.4f}")
            print(f"  V: min={self.V.min().item():.4f}, max={self.V.max().item():.4f}, norm={torch.norm(self.V).item():.4f}")
            phi_g_norms = torch.norm(phi_g, p=2, dim=-1)
            psi_c_norms = torch.norm(psi_c, p=2, dim=-1)
            print(f"  phi_g (pre-norm): min={phi_g.min().item():.4f}, max={phi_g.max().item():.4f}")
            print(f"  phi_g norms: min={phi_g_norms.min().item():.6e}, max={phi_g_norms.max().item():.6e}, zeros={((phi_g_norms < 1e-10).sum().item())}")
            print(f"  psi_c (pre-norm): min={psi_c.min().item():.4f}, max={psi_c.max().item():.4f}")
            print(f"  psi_c norms: min={psi_c_norms.min().item():.6e}, max={psi_c_norms.max().item():.6e}, zeros={((psi_c_norms < 1e-10).sum().item())}")

        phi_g = F.normalize(phi_g, p=2, dim=-1, eps=1e-12)
        psi_c = F.normalize(psi_c, p=2, dim=-1, eps=1e-12)

        if debug:
            phi_g_norms_post = torch.norm(phi_g, p=2, dim=-1)
            psi_c_norms_post = torch.norm(psi_c, p=2, dim=-1)
            print(f"  phi_g (post-norm): min={phi_g.min().item():.4f}, max={phi_g.max().item():.4f}")
            print(f"  phi_g post-norms: min={phi_g_norms_post.min().item():.6f}, max={phi_g_norms_post.max().item():.6f}")
            print(f"  psi_c (post-norm): min={psi_c.min().item():.4f}, max={psi_c.max().item():.4f}")
            print(f"  psi_c post-norms: min={psi_c_norms_post.min().item():.6f}, max={psi_c_norms_post.max().item():.6f}")

        if cell_indices is not None and gene_indices is not None:
            batch_size = cell_indices.size(0)

            phi_batch = phi_g[gene_indices]
            psi_batch = psi_c[cell_indices]

            hadamard = phi_batch * psi_batch

            a_norm = F.normalize(self.a.unsqueeze(0), p=2, dim=-1, eps=1e-12).squeeze(0)
            z_pred = torch.matmul(hadamard, a_norm)

            if debug:
                print(f"  a (raw): min={self.a.min().item():.4f}, max={self.a.max().item():.4f}, norm={torch.norm(self.a).item():.4f}")
                print(f"  a_norm: min={a_norm.min().item():.4f}, max={a_norm.max().item():.4f}, norm={torch.norm(a_norm).item():.6f}")
                hadamard_norms = torch.norm(hadamard, p=2, dim=-1)
                print(f"  hadamard: min={hadamard.min().item():.4f}, max={hadamard.max().item():.4f}")
                print(f"  hadamard norms: min={hadamard_norms.min().item():.6f}, max={hadamard_norms.max().item():.6f}, mean={hadamard_norms.mean().item():.6f}")
                print(f"  z_pred: min={z_pred.min().item():.4f}, max={z_pred.max().item():.4f}, mean={z_pred.mean().item():.4f}")
                if torch.isnan(z_pred).any() or torch.isinf(z_pred).any():
                    print(f"  WARNING: z_pred contains NaN={torch.isnan(z_pred).any().item()} or Inf={torch.isinf(z_pred).any().item()}")

            if self.b is not None:
                z_pred = z_pred + self.b

            if torch.isnan(z_pred).any() or torch.isinf(z_pred).any():
                raise ValueError(f"Decoder produced NaN/Inf! NaN: {torch.isnan(z_pred).sum()}, Inf: {torch.isinf(z_pred).sum()}")
            if z_pred.abs().max() > 1000:
                raise ValueError(f"Decoder explosion detected! Max pred: {z_pred.abs().max().item():.2e}, z_g max: {z_g.abs().max().item():.2f}, s_c max: {s_c.abs().max().item():.2f}")

            return z_pred

        else:
            a_norm = F.normalize(self.a.unsqueeze(0), p=2, dim=-1).squeeze(0)
            z_matrix = torch.einsum('cr,r,gr->cg', psi_c, a_norm, phi_g)

            if self.b is not None:
                z_matrix = z_matrix + self.b

            return z_matrix

    def get_gene_factors(
        self,
        z_g: torch.Tensor
    ) -> torch.Tensor:
        return torch.matmul(z_g, self.U)

    def get_cell_factors(
        self,
        s_c: torch.Tensor
    ) -> torch.Tensor:
        return torch.matmul(s_c, self.V)


class StateConditionedGRN(nn.Module):

    def __init__(
        self,
        gene_embedding_dim: int,
        cell_embedding_dim: int,
        rank: int = 16,
        use_sigmoid: bool = True
    ):
        super().__init__()

        self.gene_embedding_dim = gene_embedding_dim
        self.cell_embedding_dim = cell_embedding_dim
        self.rank = rank
        self.use_sigmoid = use_sigmoid

        self.U_w = nn.Parameter(torch.randn(gene_embedding_dim, rank))
        self.V_w = nn.Parameter(torch.randn(gene_embedding_dim, rank))

        self.A = nn.Parameter(torch.randn(rank, cell_embedding_dim))

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.U_w)
        nn.init.xavier_uniform_(self.V_w)
        nn.init.xavier_uniform_(self.A, gain=0.1)

    def get_grn_operator(
        self,
        s_c: torch.Tensor
    ) -> torch.Tensor:
        batch_size = s_c.size(0)

        diag_values = torch.matmul(self.A, s_c.T).T

        W = torch.einsum('gr,br,hr->bgh', self.U_w, diag_values, self.V_w)

        return W

    def forward(
        self,
        z_g: torch.Tensor,
        s_c: torch.Tensor,
        edge_indices: Optional[torch.Tensor] = None,
        return_operator: bool = False
    ) -> Dict[str, torch.Tensor]:
        if s_c.dim() == 1:
            s_c = s_c.unsqueeze(0)

        batch_size = s_c.size(0)
        n_genes = z_g.size(0)

        W = self.get_grn_operator(s_c)

        if edge_indices is not None:
            n_edges = edge_indices.size(0)

            z_source = z_g[edge_indices[:, 0]]
            z_target = z_g[edge_indices[:, 1]]

            if batch_size == 1:
                W_single = W[0]
                edge_logits = (z_source @ W_single * z_target).sum(dim=-1)

            else:
                raise NotImplementedError(
                    "Multiple cells with specific edges not yet implemented"
                )

        else:
            if batch_size == 1:
                W_single = W[0]
                edge_logits = torch.matmul(
                    z_g, torch.matmul(W_single, z_g.T)
                )

            else:
                edge_logits = torch.einsum(
                    'gi,bij,hj->bgh', z_g, W, z_g
                )

        if self.use_sigmoid:
            edge_probs = torch.sigmoid(edge_logits)
        else:
            edge_probs = edge_logits

        output = {
            'edge_probs': edge_probs,
            'edge_logits': edge_logits
        }

        if return_operator:
            output['grn_operator'] = W

        return output

    def get_cell_specific_grn(
        self,
        z_g: torch.Tensor,
        s_c: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        output = self.forward(z_g, s_c)
        edge_probs = output['edge_probs']

        return (edge_probs > threshold).float()

    def spectral_norm(
        self,
        s_c: torch.Tensor
    ) -> torch.Tensor:
        W = self.get_grn_operator(s_c)

        if W.dim() == 3:
            W = W[0]

        _, S, _ = torch.svd(W)
        return S[0]
