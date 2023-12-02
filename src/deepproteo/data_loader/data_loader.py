"""Module dedicated to the DataLoader class."""
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf


class DataLoader:
    """DataLoader for the protein dataset."""

    def __init__(
        self,
        word2id: Dict[str, int],
        fam2label: Dict[str, int],
        max_len: int,
        data_path: os.PathLike,
        split: str,
    ):
        self.word2id = word2id
        self.fam2label = fam2label
        self.max_len = max_len
        self.data_path = data_path
        self.split = split

    @staticmethod
    def reader(partition: str, data_path: os.PathLike) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Read data from files."""

        data = []
        for file_name in os.listdir(os.path.join(data_path, partition)):
            with open(os.path.join(data_path, partition, file_name), "r", encoding="utf-8") as file:
                data.append(
                    pd.read_csv(file, index_col=None, usecols=["sequence", "family_accession"])
                )

        all_data = pd.concat(data)

        return all_data["sequence"], all_data["family_accession"]

    def _generate_data(self) -> tf.data.Dataset:
        """Generator that yields data."""

        data, labels = self.reader(partition=self.split, data_path=self.data_path)

        for index in range(len(data)):
            # Get sequence and label
            seq = self.preprocess_seq(data.iloc[index].values)

            label = self.preprocess_label(
                self.fam2label.get(labels.iloc[index].values.tolist()[0], self.fam2label["<unk>"])
            )

            yield {"sequence": seq, "target": label}

    def get_tf_dataset(self) -> tf.data.Dataset:
        """Return a tf.data.Dataset object."""

        return tf.data.Dataset.from_generator(
            self._generate_data,
            output_types={"sequence": tf.int32, "target": tf.int32},
            output_shapes={
                "sequence": tf.TensorShape([self.max_len, len(self.word2id)]),
                "target": tf.TensorShape([len(self.fam2label)]),
            },
        )

    def preprocess_seq(self, text: np.ndarray) -> tf.Tensor:
        """Preprocess text."""
        seq = []

        # Encode into IDs
        for word in text[: self.max_len]:
            seq.append(self.word2id.get(word, self.word2id["<unk>"]))

        # Pad to maximal length
        if len(seq) < self.max_len:
            seq += [self.word2id["<pad>"] for _ in range(self.max_len - len(seq))]

        # Convert list into tensor
        seq = tf.convert_to_tensor(seq, dtype=tf.int32)

        # One-hot encode
        one_hot_seq = tf.one_hot(seq, depth=len(self.word2id))

        # Permute channel (one-hot) dim first,
        # don't use this for TF unless you switch to NHWC in the model
        # one_hot_seq = tf.transpose(one_hot_seq, perm=[1, 0])

        return one_hot_seq

    def preprocess_label(self, label: int) -> tf.Tensor:
        """Preprocess label."""
        label = tf.convert_to_tensor(np.array(label), dtype=tf.int32)

        one_hot_label = tf.one_hot(label, depth=len(self.fam2label))

        return one_hot_label
