import tensorflow as tf
from tensorflow import keras

from deepproteo.model import ProtCNN


def test_prot_cnn_can_be_trained_on_simple_input():
    """Test that ProtCNN can be trained on simple input."""
    # Generate random input
    num_classes = 2
    batch_size = 1

    x = tf.constant(
        [
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 1, 0, 1, 0],
            ]
        ],
        dtype=tf.float32,
    )

    y = tf.constant([[1, 0]])

    # Build model
    model = ProtCNN(
        num_classes=num_classes,
        conv_out_channels=8,
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="categorical_crossentropy"
    )

    # Train model
    history = model.fit(x, y, epochs=1, batch_size=batch_size, verbose=0)

    # Predict
    y_pred = model.predict(x)

    # Assert that predictions are of the right shape
    assert y_pred.shape == (batch_size, num_classes)
    assert history.history["loss"][0] > 0.0
    assert history.history["loss"][0] != float("inf")
    assert history.history["loss"][0] != float("-inf")
    assert history.history["loss"][0] != float("nan")
