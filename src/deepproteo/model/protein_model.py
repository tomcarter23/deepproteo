from typing import Tuple, Type, Union

import tensorflow as tf
from tensorflow import keras


class ProteinModel(keras.Model):  # pylint: disable=abstract-method
    """Protein model class."""

    def __init__(
        self,
        model: Type[keras.layers.Layer],
        input_name: str,
        input_shape: Union[tf.TensorShape, Tuple[int, ...]],
        output_name: str,
        name: str = "ProteinModel",
        **kwargs,
    ):
        """Initialize the model."""
        input_tensor = keras.Input(name=input_name, shape=input_shape)

        x = model(input_tensor)

        # setup model inputs and outputs
        keras.Model.__init__(
            self, name=name, inputs={input_name: input_tensor}, outputs={output_name: x}, **kwargs
        )

        self.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={output_name: "categorical_crossentropy"},
        )

        self.input_name = input_name
        self.output_name = output_name
        self.model = model

    def train_step(self, data):
        """Train step for the model keras model.

        Overriding allows us to use the inputs and compare them with the y_pred.
        This way, we don't have to pass in the additional output tensors in the fitting process.
        """

        x = data[self.input_name]
        y = data[self.output_name]

        with tf.GradientTape() as tape:
            # Forward pass
            y_pred = self(x, training=True)
            # Compute the loss value
            loss = self.compute_loss(y=y, y_pred=y_pred, sample_weight=None)

        # Compute gradients
        self.optimizer.minimize(loss, self.trainable_variables, tape=tape)

        metrics = self.compute_metrics(data, y, y_pred, sample_weight=None)

        return metrics

    # AFAIK: The most convenient method to print model.summary()
    # similar to the sequential or functional API like.
    def build_graph(self, shape):
        x = keras.Input(shape=shape)
        return keras.Model(inputs=[x], outputs=self.call(x))
