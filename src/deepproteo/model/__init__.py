"""Model module."""
from .prot_cnn import ProtCNN
from .protein_model import ProteinModel
from .residual_block import ResidualBlock

__all__ = ["ResidualBlock", "ProtCNN", "ProteinModel"]
