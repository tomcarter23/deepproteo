import argparse
import datetime
import json
import os
import pathlib
from typing import Any, Dict, Optional

import yaml

from deepproteo import api, schema
from deepproteo.banner import print_banner


def parse_args():
    """Parse command line arguments."""

    print_banner()

    print("Welcome to DeepProteo!")
    print("You are running dptrain, the command line interface for training a model. \n")

    default_config = schema.ProteinModelConfig()

    parser = argparse.ArgumentParser(
        prog="dptrain", description="Train a model to predict protein sequences."
    )
    parser.add_argument(
        metavar="tokenization.json",
        type=pathlib.Path,
        help="path to tokenization config file.",
        dest="tokenization",
    )
    parser.add_argument(
        metavar="config.yaml",
        dest="config",
        type=pathlib.Path,
        help="path to model config file.",
    )
    parser.add_argument(
        "-g",
        "--generate-config",
        metavar="default-model-config.yaml",
        action=GenerateAction,
        generate_arg="default-model-config.yaml",
        type=pathlib.Path,
        help="Generate a config file with default values.",
    )
    parser.add_argument(
        "-o",
        "--out-name",
        metavar="out_name",
        dest="out_name",
        type=pathlib.Path,
        help="The destination path for the trained model, configs and tensorboard logs.",
    )
    parser.add_argument(
        "-e",
        "--epochs",
        metavar="epochs",
        dest="e",
        type=int,
        help=f"The number of training epochs. (default: {default_config.train.epochs})",
    )
    parser.add_argument(
        "-bs",
        "--batch-size",
        metavar="batch_size",
        dest="bs",
        type=int,
        help="The batch size used during training. (default: "
        f"{default_config.train.batch_size})",
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        metavar="verbosity",
        dest="v",
        type=int,
        help="The training verbosity level. (default: 2)",
    )
    return parser.parse_args()


def train():
    """Train a model to predict protein sequences."""

    args = parse_args()

    config = get_config(args)

    with open(args.tokenization, "r", encoding="utf-8") as file:
        tokenization_config = json.load(file)

    output_name = args.out_name or datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

    trained_model = api.train(
        config=config,
        logs_dir=output_name,
        tokenization_config=tokenization_config,
        verbosity=args.v or 2,
    )

    models_and_configs_path = pathlib.Path("models_and_configs") / output_name

    try:
        os.makedirs(models_and_configs_path)
    except (FileExistsError, PermissionError, NotADirectoryError, OSError):
        pass

    print(f"Saving model and configs to directory... {models_and_configs_path}")

    trained_model.save(models_and_configs_path / "model.keras")

    with open(models_and_configs_path / "tokenization.json", "w", encoding="utf-8") as file:
        json.dump(tokenization_config, file, indent=4)

    with open(models_and_configs_path / "config.yaml", "w", encoding="utf-8") as file:
        yaml.dump(config.dict(), file, indent=4)


def get_config(args) -> schema.ProteinModelConfig:
    """Get the config and append with any additional, separate command line arguments.

    Returns:
        ProteinModelConfig: The config to use for the ProteinModel.
    """

    d = yaml.full_load(args.config.read_text()) if args.config is not None else None
    config = load_and_validate_config(d)

    if args.e is not None:
        config.train.epochs = args.e
    if args.bs is not None:
        config.train.batch_size = args.bs

    return config


def generate_default_config() -> Dict[str, Any]:
    """Generates the default config for ProteinModel."""

    return schema.ProteinModelConfig().dict()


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
        return schema.ProteinModelConfig()
    return schema.ProteinModelConfig(**config)


class GenerateAction(argparse.Action):  # pylint: disable=too-few-public-methods
    """Action to generate a default config file and exit."""

    def __init__(self, option_strings, dest, generate_arg, **kwargs):
        self.generate_arg = generate_arg
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        generate_config_and_save(self.generate_arg)
        parser.exit()
