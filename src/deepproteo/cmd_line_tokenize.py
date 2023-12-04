import argparse
import json
import os
import pathlib
from typing import Dict, List, Tuple

import pandas as pd

from deepproteo.banner import print_banner


def parse_args():
    """Parse command line arguments."""

    print_banner()

    print("Welcome to DeepProteo!")
    print(
        "You are running dptokenize, the command line "
        "interface for generating a protein tokenization. \n"
    )

    parser = argparse.ArgumentParser(
        prog="dptokenize", description="Generatate token configuration for protein sequences."
    )
    parser.add_argument("data", metavar="data", type=pathlib.Path, help="The path to the data.")
    parser.add_argument(
        "--split", metavar="split", type=pathlib.Path, help="The split to use for the data."
    )
    parser.add_argument(
        "--vocab-exclude", metavar="vocab_exclude", type=list, help="List of the vocab to exclude."
    )
    parser.add_argument(
        "-o",
        "--out-model",
        metavar="out_file",
        dest="out_file",
        type=pathlib.Path,
        help="The destination path for generated json config.",
    )
    return parser.parse_args()


def tokenize():
    """Generate tokenization config for protein sequences."""

    args = parse_args()

    # Load data
    data, targets = reader(partition=args.split, data_path=args.data)

    # Build labels
    fam2label = build_labels(targets)

    # Build vocabulary
    word2id = build_vocab(data, to_exclude=args.vocab_exclude or [])

    # Save config
    config = {
        "word2id": word2id,
        "fam2label": fam2label,
    }

    if args.out_file is not None:
        print(f"Saving config to file... {args.out_file}")
        with open(args.out_file, "w", encoding="utf-8") as file:
            json.dump(config, file, indent=4)
    else:
        print(config)


def reader(partition: str, data_path: os.PathLike) -> Tuple[pd.Series, pd.Series]:
    """Read data from files.

    Args:
        partition: Partition to load.
        data_path: Path to the data.
    """

    data = []
    for file_name in os.listdir(os.path.join(data_path, partition)):
        with open(os.path.join(data_path, partition, file_name), "r", encoding="utf-8") as file:
            data.append(pd.read_csv(file, index_col=None, usecols=["sequence", "family_accession"]))

    all_data = pd.concat(data)

    return all_data["sequence"], all_data["family_accession"]


def build_labels(targets: pd.Series) -> Dict[str, int]:
    """Build labels from targets.

    Args:
        targets: Series of targets.
    """

    unique_targets = targets.unique()
    fam2label = {target: i for i, target in enumerate(unique_targets, start=1)}
    fam2label["<unk>"] = 0
    print(f"Extracted {len(fam2label)} labels.")
    return fam2label


def build_vocab(data, to_exclude: List[str]):
    """Build vocabulary from data.

    Args:
        data: List of sequences.
        to_exclude: List of AAs to exclude from the vocabulary.
    """

    # Build the vocabulary
    voc = set()
    exclude_amino_acids = set(to_exclude)
    for sequence in data:
        voc.update(sequence)

    unique_amino_acidss = sorted(voc - exclude_amino_acids)

    # Build the mapping
    word2id = {w: i for i, w in enumerate(unique_amino_acidss, start=2)}
    word2id["<pad>"] = 0
    word2id["<unk>"] = 1

    print(f"Built {len(word2id)} length vocab.")

    return word2id
