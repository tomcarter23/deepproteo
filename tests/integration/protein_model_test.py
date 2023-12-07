import os
import math

import tensorflow as tf
from tensorflow import keras

from deepproteo.data_loader import DataLoader
from deepproteo.layer import ProtCNN
from deepproteo.model import ProteinModel
from deepproteo.utils import get_project_root

TEST_DATA_PATH = get_project_root() / "../tests/test_data"


def test_prot_cnn_can_be_trained_on_simple_input():
    """Test that ProteinModel can be trained on simple input."""

    batch_size = 1
    num_classes = 3

    # load test input
    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    tf_dataset = data_loader.get_tf_dataset().batch(1)

    model = ProtCNN(
        num_classes=num_classes,
        conv_out_channels=8,
        res_kernel_size=3,
        max_pool_size=3,
    )

    # Build model
    protmodel = ProteinModel(
        model=model,
        input_name="sequence",
        output_name="target",
        input_data_shape=(10, 5),
    )

    # Train model
    history = protmodel.fit(tf_dataset, epochs=1, verbose=0)

    input_for_prediction = {
        "sequence": tf.constant(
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
        )
    }

    # Predict
    y_pred = protmodel.predict(input_for_prediction, verbose=0)

    # Assert that predictions are of the right shape
    assert y_pred["target"].shape == (batch_size, num_classes)

    # Assert that loss is meaningful
    assert history.history["loss"][0] > 0.0
    assert history.history["loss"][0] != float("inf")
    assert history.history["loss"][0] != float("-inf")
    assert not math.isnan(history.history["loss"][0])


def test_protein_model_can_be_trained_saved_loaded_and_predicted_on():
    """Test that ProteinModel can be trained on simple input, saved, loaded and predict."""

    batch_size = 1
    num_classes = 3

    # load test input
    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    tf_dataset = data_loader.get_tf_dataset().batch(1)

    model = ProtCNN(
        num_classes=num_classes,
        conv_out_channels=8,
        res_kernel_size=3,
        max_pool_size=3,
    )

    # Build model
    protmodel = ProteinModel(
        model=model,
        input_name="sequence",
        output_name="target",
        input_data_shape=(10, 5),
    )

    # Train model
    protmodel.fit(tf_dataset, epochs=1, verbose=0)

    # Save model
    protmodel.save("test_model.tmp.keras")

    # Load model
    protmodel_loaded = keras.models.load_model("test_model.tmp.keras")

    os.remove("test_model.tmp.keras")

    input_for_prediction = {
        "sequence": tf.constant(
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
        )
    }

    # Predict
    y_pred = protmodel_loaded.predict(input_for_prediction, verbose=0)

    # Assert that predictions are of the right shape
    assert y_pred["target"].shape == (batch_size, num_classes)
