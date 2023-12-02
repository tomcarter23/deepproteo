import argparse
import datetime
import json
import pathlib
from typing import Any, Dict, Optional

import tensorflow as tf
import yaml
from tensorflow import keras

from deepproteo import schema

from .data_loader import DataLoader


def parse_args():
    """Parse command line arguments."""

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
        metavar="default-config.yaml",
        action=InitAction,
        generate_arg="default-config.yaml",
        type=pathlib.Path,
        help="Generate a config file with default values.",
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
        "-rv",
        "--run-version",
        metavar="run_version",
        dest="run_version",
        type=str,
        help="The label to give to the current run. "
        "(default: current date and time in format '%Y-%m-%d_%H:%M:%S')",
    )
    return parser.parse_args()


def train():
    """Train a model to predict protein sequences."""

    args = parse_args()

    config = get_config(args)

    with open(args.tokenization, "r", encoding="utf-8") as file:
        tokenization_config = json.load(file)

    data_loader_train = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.train_data_loader.get_kwargs(),
    )

    data_loader_valid = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.valid_data_loader.get_kwargs(),
    )

    tf_dataset = (
        data_loader_train.get_tf_dataset()
        .batch(config.train.batch_size)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )
    tf_dataset_valid = (
        data_loader_valid.get_tf_dataset()
        .batch(config.train.batch_size)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )

    prot_model = config.get_model(
        input_data_shape=tf_dataset.element_spec[config.input_name].shape[1:],
        num_classes=len(tokenization_config["fam2label"]),
    )

    run_version = args.run_version or datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

    # Train model
    prot_model.fit(
        tf_dataset,
        validation_data=tf_dataset_valid,
        epochs=config.train.epochs,
        steps_per_epoch=config.train.steps_per_epoch,
        validation_steps=config.train.validation_steps,
        callbacks=keras.callbacks.TensorBoard(
            log_dir=f"{config.train.tensorboard_log_dir}/{run_version}",
            histogram_freq=0,
        ),
    )


def get_config(args) -> schema.ProteinModelConfig:
    """Get the config and append with any additional, separate command line arguments.

    Returns:
        SynthesizerConfig: The config to use for synthesis.
    """

    d = yaml.full_load(args.config.read_text()) if args.config is not None else None
    config = load_and_validate_config(d)

    if args.e is not None:
        config.train.epochs = args.e
    if args.bs is not None:
        config.train.batch_size = args.bs

    return config


def generate_default_config() -> Dict[str, Any]:
    """Generates the default config for the supplied
    DataFrame to be used in training and synthesis."""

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


class InitAction(argparse.Action):  # pylint: disable=too-few-public-methods
    """Action to generate a default config file and exit."""

    def __init__(self, option_strings, dest, generate_arg, **kwargs):
        self.generate_arg = generate_arg
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        generate_config_and_save(self.generate_arg)
        parser.exit()
