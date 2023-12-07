"""Module providing the ResidualBlock component of ProtCNN."""
from typing import Any, Dict, Optional

import tensorflow as tf
from tensorflow import keras


class ResidualBlock(keras.layers.Layer):
    """
    The residual block used by ProtCNN (https://www.biorxiv.org/content/10.1101/626507v3.full).

    Args:
        out_channels: Number of output channels in each convolution layer.
        kernel_size: Kernel size of the convolution layers.
        dilation: Dilation rate of the first convolution layer.
        name: Name of the layer.
    """

    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        dilation: Optional[int] = 1,
        name: str = "ResidualBlock",
        **kwargs,
    ):
        """Initialize residual block."""
        super().__init__(name=name, **kwargs)
        self.out_channels = out_channels
        self.dilation = dilation
        self.kernel_size = kernel_size

        self.activation = keras.layers.ReLU()

        self.batch_norm_1 = keras.layers.BatchNormalization()
        self.conv_1 = keras.layers.Conv1D(
            filters=self.out_channels,
            kernel_size=kernel_size,
            use_bias=False,
            padding="same",
            dilation_rate=self.dilation,
            name=f"{self.name}_conv_1",
            data_format="channels_last",
        )

        self.batch_norm_2 = keras.layers.BatchNormalization()
        self.conv_2 = keras.layers.Conv1D(
            filters=self.out_channels,
            kernel_size=kernel_size,
            use_bias=False,
            padding="same",
            dilation_rate=1,
            name=f"{self.name}_conv_2",
            data_format="channels_last",
        )

    def call(self, inputs, *args, **kwargs):  # pylint: disable=unused-argument
        """Pass inputs through residual layer.

        Args:
            inputs: Input tensor.

        Returns:
            Output tensor.
        """
        residual = inputs

        x = self.batch_norm_1(inputs)
        x = self.activation(x)
        x = self.conv_1(x)

        x = self.batch_norm_2(x)
        x = self.activation(x)
        x = self.conv_2(x)

        x = x + residual  # add residual

        return x

    def build(self, input_shape: tf.TensorShape) -> None:
        """Build the residual layer calling build sub layers.

        Args:
            input_shape: Input shape of the layer.
        """
        self.batch_norm_1.build(input_shape=input_shape)
        conv_1_input_shape = self.batch_norm_1.compute_output_shape(input_shape=input_shape)
        self.conv_1.build(input_shape=conv_1_input_shape)

        batch_norm_2_input_shape = self.conv_1.compute_output_shape(input_shape=conv_1_input_shape)
        self.batch_norm_2.build(input_shape=batch_norm_2_input_shape)
        conv_2_input_shape = self.batch_norm_2.compute_output_shape(
            input_shape=batch_norm_2_input_shape
        )
        self.conv_2.build(input_shape=conv_2_input_shape)

    @classmethod
    def from_config(cls, config):
        """Build residual layer from config."""
        return cls(
            dilation=config["dilation"],
            name=config["name"],
            out_channels=config["out_channels"],
            kernel_size=config["kernel_size"],
        )

    def get_config(self) -> Dict[str, Any]:
        """Return config of residual layer."""
        config = super().get_config()
        config.update(dilation=self.dilation)
        config.update(out_channels=self.out_channels)
        config.update(kernel_size=self.kernel_size)
        return config
