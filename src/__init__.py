"""
scRegNet: Two-tower architecture for single-cell gene regulatory network inference
"""

__version__ = "0.1.0"

from .model.scregnet import scRegNet
from .train.trainer import scRegNetTrainer

__all__ = ["scRegNet", "scRegNetTrainer"]