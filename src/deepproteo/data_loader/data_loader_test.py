import tensorflow as tf
from tensorflow import keras

from ..model import ProtCNN, ProteinModel
from .data_loader import DataLoader


def test_data_loader_yields_one_element_of_train_data():

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path="/Users/tomcarter/instadeep/deepproteo/random_split",
        split="train",
    )

    tf_dataset = (
        tf.data.Dataset.from_generator(
            data_loader.generate_dataset,
            output_types={"sequence": tf.int32, "target": tf.int32},
            output_shapes={"sequence": tf.TensorShape([10, 5]), "target": tf.TensorShape([3])},
        )
        .shuffle(10000)
        .batch(1)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )

    model = ProteinModel(
        model=ProtCNN(
            num_classes=len(fam2label),
            conv_out_channels=8,
        ),
        input_name="sequence",
        input_shape=(10, 5),
        output_name="target",
    )

    print("here")
    # Train model
    model.fit(tf_dataset, epochs=1, verbose=3)
