import tensorflow as tf


class SimpleModel(tf.keras.layers.Layer):
    """Simple model added here for testing purposes."""

    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes

        self.flatten = tf.keras.layers.Flatten()
        self.dense = tf.keras.layers.Dense(num_classes, activation="softmax")

    def call(self, inputs):
        inputs = self.flatten(inputs)
        return self.dense(inputs)

    @classmethod
    def from_config(cls, config):
        return cls(num_classes=config["num_classes"])

    def get_config(self):
        config = super().get_config()
        config.update({"__class__": self.__class__.__name__})
        config.update({"num_classes": self.num_classes})
        return config
