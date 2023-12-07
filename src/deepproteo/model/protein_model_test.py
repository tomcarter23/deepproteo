import math

import tensorflow as tf

from ..layer.prot_cnn import ProtCNN
from .protein_model import ProteinModel


def test_protein_model_instantiates_correctly_with_protcnn():
    """Test that ProteinModel is instantiated correctly."""
    # Arrange
    model = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)
    input_name = "input_name"
    input_data_shape = (100, 20)
    output_name = "output_name"

    # Act
    prot_model = ProteinModel(
        model=model,
        input_name=input_name,
        input_data_shape=input_data_shape,
        output_name=output_name,
    )

    # Assert
    assert prot_model.model == model
    assert prot_model.input_name == input_name
    assert prot_model.input_data_shape == input_data_shape
    assert prot_model.output_name == output_name


def test_protein_model_get_config_from_config_returns_same_object():
    """Test that ProteinModel get_config_from_config returns same object."""
    # Arrange
    model = ProtCNN(conv_out_channels=32, num_classes=2, res_kernel_size=3, max_pool_size=3)
    input_name = "input_name"
    input_data_shape = (100, 20)
    output_name = "output_name"
    prot_model = ProteinModel(
        model=model,
        input_name=input_name,
        input_data_shape=input_data_shape,
        output_name=output_name,
    )

    # Act
    prot_model_new = ProteinModel.from_config(config=prot_model.get_config())

    # Assert
    assert prot_model_new.model.__class__.__name__ == prot_model.model.__class__.__name__
    assert prot_model_new.input_name == prot_model.input_name
    assert prot_model_new.input_data_shape == prot_model.input_data_shape
    assert prot_model_new.output_name == prot_model.output_name


def test_protein_model_with_custom_keras_layer():
    """Test that ProteinModel works with custom keras layer."""

    class MyCustomModel(tf.keras.layers.Layer):  # pylint: disable=too-few-public-methods
        """A custom layer that has one dense layer."""

        def __init__(self, num_classes, **kwargs):
            super().__init__(**kwargs)
            self.num_classes = num_classes

            self.flatten = tf.keras.layers.Flatten()
            self.dense = tf.keras.layers.Dense(num_classes, activation="softmax")

        def call(self, inputs):
            inputs = self.flatten(inputs)
            return self.dense(inputs)

    prot_model = ProteinModel(
        model=MyCustomModel(num_classes=3),
        input_name="input_name",
        input_data_shape=(10, 5),
        output_name="output_name",
    )

    assert prot_model.model.__class__.__name__ == "MyCustomModel"

    test_input_data = {
        "input_name": tf.constant(
            [
                [
                    [0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1],
                    [0, 0, 1, 0, 0],
                ]
            ]
        ),
        "output_name": tf.constant([[1.0, 0.0, 0.0]]),
    }

    history = prot_model.fit(test_input_data)

    assert history.history["loss"][0] > 0.0
    assert history.history["loss"][0] != float("inf")
    assert history.history["loss"][0] != float("-inf")
    assert not math.isnan(history.history["loss"][0])
