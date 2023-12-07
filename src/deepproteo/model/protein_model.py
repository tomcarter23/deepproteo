from typing import Tuple, Type, Union

import tensorflow as tf
from tensorflow import keras

from deepproteo import layer


class ProteinModel(keras.Model):  # pylint: disable=abstract-method
    """Protein model class. This class is a wrapper around a set of
    keras layers that are used to build a model for protein data.

    Args:
        model: Keras layer that will be used to build the model.
        input_name: Name of the input tensor.
        input_data_shape: Shape of the input data.
        output_name: Name of the output tensor.
        name: Name of the model.
    """

    def __init__(
        self,
        model: Type[keras.layers.Layer],
        input_name: str,
        input_data_shape: Union[tf.TensorShape, Tuple[int, ...]],
        output_name: str,
        name: str = "ProteinModel",
        **kwargs,
    ):
        """Initialize the model."""
        input_tensor = keras.Input(name=input_name, shape=input_data_shape)

        x = model(input_tensor)

        # setup model inputs and outputs
        super().__init__(
            name=name, inputs={input_name: input_tensor}, outputs={output_name: x}, **kwargs
        )

        self.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={output_name: keras.losses.CategoricalCrossentropy()},
            metrics={output_name: keras.metrics.CategoricalAccuracy()},
        )

        # NOTE: These class variable assignments have to come after
        # the call to super().__init__() to avoid errors
        self.input_name = input_name
        self.output_name = output_name
        self.input_data_shape = input_data_shape
        self.model = model

    @tf.function
    def train_step(self, data):
        """Train step for the model keras model.

        Overriding allows us to use the x and y features to be extracted from the tf.data.Dataset.
        """

        x = data[self.input_name]
        y = data[self.output_name]

        sample_weight = None
        if "sample_weight" in data:
            sample_weight = data["sample_weight"]

        with tf.GradientTape() as tape:
            # Forward pass
            y_pred = self(x, training=True)
            # Compute the loss value
            loss = self.compute_loss(y=y, y_pred=y_pred, sample_weight=sample_weight)

        # Compute gradients
        self.optimizer.minimize(loss, self.trainable_variables, tape=tape)

        metrics = self.compute_metrics(data, y, y_pred, sample_weight=sample_weight)

        return metrics

    @tf.function
    def test_step(self, data):
        """Test step for the model keras model."""

        # Unpack the data
        x, y = data[self.input_name], data[self.output_name]

        # Compute predictions
        y_pred = self(x, training=False)
        # Updates the metrics tracking the loss
        self.compute_loss(y=y, y_pred=y_pred)
        # Update the metrics.
        for metric in self.metrics:
            if metric.name != "loss":
                metric.update_state(y, y_pred[self.output_name])
        # Return a dict mapping metric names to current value.
        # Note that it will include the loss (tracked in self.metrics).
        return {m.name: m.result() for m in self.metrics}

    def predict_step(self, data, **kwargs):
        """Predict step for the model keras model.

        Overriding allows us to use the x feature to be extracted from the data.
        """

        x = data[self.input_name]

        return super().predict_step(x, **kwargs)

    @classmethod
    def from_config(cls, config, custom_objects=None):
        """Create a ProtCNN from its config."""

        model_class = config["model"]["__class__"]
        model = getattr(layer, model_class)
        model = model.from_config(config["model"])
        return cls(
            model=model,
            input_name=config["input_name"],
            input_data_shape=config["input_data_shape"],
            output_name=config["output_name"],
            name=config["name"],
        )

    def get_config(self):
        """Return the config of the model."""
        config = super().get_config()
        config.update(
            {
                "model": self.model.get_config(),
                "input_name": self.input_name,
                "input_data_shape": self.input_data_shape,
                "output_name": self.output_name,
            }
        )
        return config
