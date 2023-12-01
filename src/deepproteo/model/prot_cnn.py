"""Module provding the ProtCNN model."""

import tensorflow as tf
from tensorflow import keras

from .residual_block import ResidualBlock


class ProtCNN(keras.Model):
    """Implementation of the ProtCNN model.

    Args:
        conv_out_channels: Number of output channels in each convolution layer.
    """

    def __init__(self, conv_out_channels: int, name: str = "ProtCNN"):
        """Initialize ProtCNN."""
        super().__init__(name=name)

        self.conv_1 = keras.layers.Conv1D(
            filters=conv_out_channels, kernel_size=1, padding=0, use_bias=False
        )
        self.residual_block_1 = ResidualBlock(out_channels=conv_out_channels, dilation=2)
        self.residual_block_1 = ResidualBlock(out_channels=conv_out_channels, dilation=3)

        self.max_pool = keras.layers.MaxPooling1D(pool_size=3, strides=2, padding=1)
        self.flatten = keras.layers.Flatten()
        self.linear = keras.layers.Dense(activation="softmax")
