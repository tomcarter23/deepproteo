"""Module dedicated to the DataLoader class."""
import os
from typing import Dict, Generator, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf


class DataLoader:
    """DataLoader for the protein dataset.


    Args:
        word2id: Dictionary mapping words to IDs.
        fam2label: Dictionary mapping families to labels.
        max_len: Maximal length of the sequences.
        data_path: Path to the data.
        split: Split to load.
    """

    def __init__(
        self,
        word2id: Dict[str, int],
        fam2label: Dict[str, int],
        max_len: int,
        data_path: os.PathLike,
        split: str,
        load_class_weight: bool = False,
    ):
        self.word2id = word2id
        self.fam2label = fam2label
        self.max_len = max_len
        self.data_path = data_path
        self.split = split
        self.load_class_weight = load_class_weight

    @staticmethod
    def reader(partition: str, data_path: os.PathLike) -> Tuple[pd.Series, pd.Series]:
        """Read data from files.

        Args:
            partition: Partition to load.
            data_path: Path to the data.
        """

        data = []
        for file_name in os.listdir(os.path.join(data_path, partition)):
            with open(os.path.join(data_path, partition, file_name), "r", encoding="utf-8") as file:
                data.append(
                    pd.read_csv(file, index_col=None, usecols=["sequence", "family_accession"])
                )

        all_data = pd.concat(data)

        return all_data["sequence"], all_data["family_accession"]

    def _generate_data(self) -> Generator[Dict[str, tf.Tensor], None, None]:
        """Generator that yields data.

        Yields:
            tf.data.Dataset elemements.
        """

        data, labels = self.reader(partition=self.split, data_path=self.data_path)

        class_weights = {}
        if self.load_class_weight:
            class_weights = self.get_class_weights(labels)

        for index in range(len(data)):
            # Get sequence and label

            seq = self.preprocess_seq(data.iloc[index])

            if seq.shape[1] > 22:
                print(data.iloc[index])

            label = self.preprocess_label(labels.iloc[index])

            if self.load_class_weight:
                sample_weight = class_weights[
                    self.fam2label.get(labels.iloc[index], self.fam2label["<unk>"])
                ]

                print({"sequence": seq, "target": label, "sample_weight": sample_weight})

                yield {"sequence": seq, "target": label, "sample_weight": sample_weight}

            else:
                print({"sequence": seq, "target": label})

                yield {"sequence": seq, "target": label}

    def get_tf_dataset(self) -> tf.data.Dataset:
        """Return a tf.data.Dataset object.

        Returns:
            tf.data.Dataset: Dataset object.
        """

        if self.load_class_weight:
            return tf.data.Dataset.from_generator(
                self._generate_data,
                output_types={
                    "sequence": tf.int32,
                    "target": tf.int32,
                    "sample_weight": tf.float32,
                },
                output_shapes={
                    "sequence": tf.TensorShape([self.max_len, len(self.word2id)]),
                    "target": tf.TensorShape((len(self.fam2label))),
                    "sample_weight": tf.TensorShape(()),
                },
            )

        return tf.data.Dataset.from_generator(
            self._generate_data,
            output_types={"sequence": tf.int32, "target": tf.int32},
            output_shapes={
                "sequence": tf.TensorShape([self.max_len, len(self.word2id)]),
                "target": tf.TensorShape((len(self.fam2label))),
            },
        )

    def preprocess_seq(self, text) -> tf.Tensor:
        """Preprocess text.

        Args:
            text: Text to preprocess.

        Returns:
            tf.Tensor: Preprocessed text.
        """

        seq = []

        # Encode into IDs
        for word in text[: self.max_len]:
            seq.append(self.word2id.get(word, self.word2id["<unk>"]))

        # Pad to maximal length
        if len(seq) < self.max_len:
            seq += [self.word2id["<pad>"] for _ in range(self.max_len - len(seq))]

        # Convert list into tensor
        seq = tf.convert_to_tensor(np.array(seq), dtype=tf.int32)

        # One-hot encode
        one_hot_seq = tf.one_hot(seq, depth=len(self.word2id))

        # Permute channel (one-hot) dim first,
        # don't use this for TF unless you switch to NHWC in the model
        # one_hot_seq = tf.transpose(one_hot_seq, perm=[1, 0])

        return one_hot_seq

    def preprocess_label(self, label) -> tf.Tensor:
        """Preprocess label.

        Args:
            label: Label to preprocess.

        Returns:
            tf.Tensor: Preprocessed label.
        """

        label_int = self.fam2label.get(label, self.fam2label["<unk>"])

        label_tf = tf.convert_to_tensor(np.array(label_int), dtype=tf.int32)

        one_hot_label = tf.one_hot(label_tf, depth=len(self.fam2label))

        return one_hot_label

    def get_class_weights(self, labels: pd.Series) -> Dict[int, float]:
        """Compute class weights as inverse of class frequencies.

        Returns:
            Dict[int, float]: Dictionary mapping class indices to weights.
        """

        class_weights: Dict[int, float] = {}
        for label in labels:
            label_int = self.fam2label.get(label, self.fam2label["<unk>"])
            class_weights[label_int] = class_weights.get(label_int, 0) + 1

        class_weights = {k: 1 / v for k, v in class_weights.items()}

        if 0 not in class_weights.keys():
            class_weights[0] = 1.0

        return dict(sorted(class_weights.items()))
