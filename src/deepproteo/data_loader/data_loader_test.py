import numpy as np

from .data_loader import DataLoader


def test_data_loader_preprocess_seq_on_one_sequence():
    """Test that data loader preprocesses one sequence correctly."""

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path="my_data",
        split="my_split"
    )

    seq = data_loader.preprocess_seq("ABCD")

    assert seq.shape == (10, 5)

    assert (
        seq.numpy()
        == np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
    ).all()


def test_data_loader_preprocess_label_on_one_label():

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    data_loader = DataLoader(
        word2id=word2id,
        fam2label=fam2label,
        max_len=10,
        data_path="my_data",
        split="my_split"
    )

    label = data_loader.preprocess_label([1])

    assert label.shape == (1,3)

    assert (
        label.numpy()
        == np.array(
            [0.0, 1.0, 0.0]
        )
    ).all()
