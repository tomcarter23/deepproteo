"""Module provding the ProtCNN."""
from typing import Any, Dict

import tensorflow as tf
from tensorflow import keras

from .residual_block import ResidualBlock


class ProtCNN(keras.layers.Layer):
    """Implementation of the ProtCNN.

    Args:
        conv_out_channels: Number of output channels in each convolution layer.
    """

    def __init__(self, conv_out_channels: int, num_classes: int, name: str = "ProtCNN"):
        """Initialize ProtCNN."""
        super().__init__(name=name)

        self.conv_out_channels = conv_out_channels
        self.num_classes = num_classes

        self.conv_1 = keras.layers.Conv1D(
            filters=conv_out_channels,
            kernel_size=1,
            use_bias=False,
            name=f"{self.name}_conv_1",
            data_format="channels_last",
        )
        self.residual_block_1 = ResidualBlock(
            out_channels=conv_out_channels, dilation=2, name=f"{self.name}_residual_block_1"
        )
        self.residual_block_2 = ResidualBlock(
            out_channels=conv_out_channels, dilation=3, name=f"{self.name}_residual_block_2"
        )

        self.max_pool = keras.layers.MaxPooling1D(
            pool_size=3, strides=2, name=f"{self.name}_max_pool"
        )
        self.flatten = keras.layers.Flatten(name=f"{self.name}_flatten")
        self.linear = keras.layers.Dense(
            num_classes, activation="softmax", name=f"{self.name}_linear"
        )

    def call(self, inputs, *args, **kwargs):  # pylint: disable=unused-argument
        """Pass inputs through ProtCNN."""
        # print(inputs)
        x = self.conv_1(inputs)
        x = self.residual_block_1(x)
        x = self.residual_block_2(x)
        x = self.max_pool(x)
        x = self.flatten(x)
        x = self.linear(x)

        return x

    def build(self, input_shape: tf.TensorShape) -> None:
        """Build the ProtCNN model calling build sub layers."""
        self.conv_1.build(input_shape=input_shape)
        residual_block_1_input_shape = self.conv_1.compute_output_shape(input_shape=input_shape)
        self.residual_block_1.build(input_shape=residual_block_1_input_shape)
        residual_block_2_input_shape = self.residual_block_1.compute_output_shape(
            input_shape=residual_block_1_input_shape
        )
        self.residual_block_2.build(input_shape=residual_block_2_input_shape)
        max_pool_input_shape = self.residual_block_2.compute_output_shape(
            input_shape=residual_block_2_input_shape
        )
        self.max_pool.build(input_shape=max_pool_input_shape)
        flatten_input_shape = self.max_pool.compute_output_shape(input_shape=max_pool_input_shape)
        self.flatten.build(input_shape=flatten_input_shape)
        linear_input_shape = self.flatten.compute_output_shape(input_shape=flatten_input_shape)
        self.linear.build(input_shape=linear_input_shape)

    @classmethod
    def from_config(cls, config):
        """Create a ProtCNN from its config."""
        return cls(
            conv_out_channels=config["conv_out_channels"],
            num_classes=config["num_classes"],
            name=config["name"],
        )

    def get_config(self) -> Dict[str, Any]:
        """Return config of ProtCNN."""
        config = super().get_config()
        config.update(__class__=self.__class__.__name__)
        config.update(conv_out_channels=self.conv_out_channels)
        config.update(num_classes=self.num_classes)
        return config
