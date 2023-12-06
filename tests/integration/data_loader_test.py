import pandas as pd

from deepproteo.model import ProteinModel
from deepproteo.layer import ProtCNN
from deepproteo.data_loader import DataLoader
from deepproteo.utils import get_project_root


TEST_DATA_PATH = get_project_root() / "../tests/test_data"


def test_data_loader_yields_one_element_of_train_data():
    """Test that data loader yields one element of train data."""

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    tf_dataset = (
        data_loader.get_tf_dataset().batch(1)
    )

    first_element = next(iter(tf_dataset))

    assert first_element["sequence"].shape == (1, 10, 5)
    assert first_element["target"].shape == (1, 3)


def test_data_loader_yields_one_element_of_train_data_and_trains_protein_model():
    """Test that data loader yields one element of train data and trains protein model."""

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    tf_dataset = (
        data_loader.get_tf_dataset().batch(1)
    )

    model = ProtCNN(
        num_classes=len(fam2label),
        conv_out_channels=8,
        res_kernel_size=3,
        max_pool_size=3,
    )

    prot_model = ProteinModel(
        model=model,
        input_name="sequence",
        input_data_shape=(10, 5),
        output_name="target",
    )

    # Train model
    history = prot_model.fit(tf_dataset, epochs=1, verbose=3)

    assert history.history["loss"][0] > 0.0
    assert history.history["loss"][0] != float("inf")
    assert history.history["loss"][0] != float("-inf")
    assert history.history["loss"][0] != float("nan")


def test_data_loader__generate_data_yields_correct_data():
    """Test that data loader yields correct data."""

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    data = data_loader._generate_data()  # pylint: disable=protected-access

    first_element = next(iter(data))

    assert first_element["sequence"].shape == (10, 5)
    assert first_element["target"].shape == (3,)
    assert first_element["target"].numpy().tolist() == [1.0, 0.0, 0.0]
    assert first_element["sequence"].numpy().tolist() == [
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
    ]


def test_data_loader_get_class_weights_gives_correct_weights():
    """Test that data loader gives correct class weights."""

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF01967.21": 1, "PF12746.7": 2}

    labels = pd.Series(["PF01967.21", "PF12746.7", "PF01967.21", "PF12746.7", "PF01967.19"])

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path=TEST_DATA_PATH,
        split="partition1",
    )

    class_weights = data_loader.get_class_weights(labels)

    assert class_weights == {0: 1.0, 1: 0.5, 2: 0.5}
