"""
Layer components for scRegNet
"""

from .graphsage import GraphSAGE
from .attention import SparseAttention
from .vae import VAE

__all__ = ["GraphSAGE", "SparseAttention", "VAE"]