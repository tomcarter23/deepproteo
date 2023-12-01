"""Model module."""
from .prot_cnn import ProtCNN
from .residual_block import ResidualBlock
from .protein_model import ProteinModel

__all__ = ["ResidualBlock", "ProtCNN", "ProteinModel"]
