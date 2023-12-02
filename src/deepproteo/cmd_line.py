import argparse
import pathlib
from typing import Any, Dict, Optional

import yaml

from .schema import TrainConfig


def parse_args():
    """Parse command line arguments."""

    default_config = TrainConfig()

    parser = argparse.ArgumentParser(
        prog="dptrain", description="Train a model to predict protein sequences."
    )
    parser.add_argument(
        "data", metavar="data", type=pathlib.Path, help="The path to the training data."
    )
    parser.add_argument(
        "--split", metavar="split", type=pathlib.Path, help="The split to use for training data."
    )
    parser.add_argument(
        "--valid-data",
        metavar="valid-data",
        type=pathlib.Path,
        help="The path to the validation data.",
    )
    parser.add_argument(
        "--valid-split",
        metavar="split",
        type=pathlib.Path,
        help="The split to use for validation data.",
    )
    parser.add_argument(
        "-o",
        "--out-model",
        metavar="out_file",
        dest="out_file",
        type=pathlib.Path,
        help="The destination path for the trained model.",
    )
    parser.add_argument(
        "-g",
        "--generate-config",
        metavar="generate.yaml",
        dest="generate",
        type=pathlib.Path,
        help="Generate a config file with default values.",
    )
    parser.add_argument(
        "-c",
        "--config",
        metavar="config.yaml",
        dest="config",
        type=pathlib.Path,
        help="Path to an optional yaml config file.",
    )
    parser.add_argument(
        "-e",
        "--epochs",
        metavar="epochs",
        dest="e",
        type=int,
        help=f"The number of training epochs. (default: {default_config.epochs})",
    )
    parser.add_argument(
        "-bs",
        "--batch-size",
        metavar="batch_size",
        dest="bs",
        type=int,
        help="The batch size used during training. (default: " f"{default_config.batch_size})",
    )
    return parser.parse_args()


def train():
    """Train a model to predict protein sequences."""

    args = parse_args()

    if args.generate is not None:
        outfile = args.generate
        generate_config_and_save(outfile)
        return


def get_config(args) -> TrainConfig:
    """Get the config and append with any additional, separate command line arguments.

    Returns:
        SynthesizerConfig: The config to use for synthesis.
    """

    d = yaml.full_load(args.config.read_text()) if args.config is not None else None
    config = load_and_validate_config(d)

    if args.e is not None:
        config.epochs = args.e
    if args.bs is not None:
        config.batch_size = args.bs

    return config


def generate_default_config() -> Dict[str, Any]:
    """Generates the default config for the supplied DataFrame to be used in training and synthesis.

    Args:
        df (Union[pd.DataFrame, ps.DataFrame]): Training data
    """

    return TrainConfig().dict()


def generate_config_and_save(out_file: pathlib.Path) -> None:
    """Generate a config file with default values and save to a yaml file."""

    config = generate_default_config()
    with open(out_file, "w", encoding="utf-8") as config_file:
        yaml.dump(config, config_file)

    print(f"YAML config written to {out_file}")


def load_and_validate_config(config: Optional[Dict] = None):
    """Read and validate the config.

    Args:
        config (dict): python dictionary object containing configuration.
    """
    if config is None:
        return TrainConfig()
    return TrainConfig(**config)
