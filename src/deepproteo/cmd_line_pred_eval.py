import argparse
import datetime
import json
import os
import pathlib
import pprint
from typing import Any, Dict, Optional

import tensorflow as tf
import yaml

from deepproteo import api, schema
from deepproteo.banner import print_banner


def parse_args():
    """Parse command line arguments."""

    print_banner()

    print("Welcome to DeepProteo!")
    print(
        "You are running dppredict, the command line interface for"
        " making predictions and evaluating a model. \n"
    )

    default_config = schema.PredictEvaluateConfig()

    parser = argparse.ArgumentParser(
        prog="dppred", description="Predict and evaluate protein sequences."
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
        help="path to predict eval config file.",
    )
    parser.add_argument(
        metavar="model",
        dest="model",
        type=pathlib.Path,
        help="Path to the model to evaluate.",
    )
    parser.add_argument(
        "-g",
        "--generate-config",
        metavar="default-pred-eval-config.yaml",
        action=GenerateAction,
        generate_arg="default-pred-eval-config.yaml",
        type=pathlib.Path,
        help="Generate a config file with default values.",
    )
    parser.add_argument(
        "-o",
        "--out-name",
        metavar="out_name",
        dest="out_name",
        type=pathlib.Path,
        help="The destination path for the evaluation results.",
    )
    parser.add_argument(
        "-bs",
        "--batch-size",
        metavar="batch_size",
        dest="bs",
        type=int,
        help=f"The batch size to use for the evaluation. (default: {default_config.batch_size})",
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        metavar="num_samples",
        dest="n",
        type=int,
        help="The number of samples to evaluate. (default: -1) which is all samples.",
    )

    args = parser.parse_args()
    return args


def predict_evaluate():
    """Predict and evaluate protein sequences using model."""

    args = parse_args()

    config = get_config(args)

    # Load the tokenization file
    with open(args.tokenization, "r", encoding="utf-8") as file:
        tokenization = json.load(file)

    model = tf.keras.models.load_model(args.model, compile=False)

    output_name = args.out_name or datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

    preds_and_eval_path = pathlib.Path("preds_and_eval") / output_name

    try:
        os.makedirs(preds_and_eval_path)
    except (FileExistsError, PermissionError, NotADirectoryError, OSError):
        pass

    # Predict and evaluate
    pred_eval_results = api.predict_evaluate(
        model=model,
        config=config,
        tokenization_config=tokenization,
        batch_size=config.batch_size,
        output_path=preds_and_eval_path,
        num_samples=args.n or -1,
    )

    eval_metrics = pred_eval_results["eval_metrics"]
    pprint.pprint(eval_metrics)

    print(f"\nSaving evaluation metrics to directory... {preds_and_eval_path}")

    with open(preds_and_eval_path / "eval_metrics.json", "w", encoding="utf-8") as file:
        json.dump(eval_metrics, file, indent=4)


def get_config(args) -> schema.PredictEvaluateConfig:
    """Get the config and append with any additional, separate command line arguments.

    Returns:
        PredictEvaluateConfig: The config to use for the ProteinModel.
    """

    d = yaml.full_load(args.config.read_text()) if args.config is not None else None
    config = load_and_validate_config(d)

    if args.bs is not None:
        config.batch_size = args.bs

    return config


def generate_default_config() -> Dict[str, Any]:
    """Generates the default config for ProteinModel."""

    return schema.PredictEvaluateConfig().dict()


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
        return schema.PredictEvaluateConfig()
    return schema.PredictEvaluateConfig(**config)


class GenerateAction(argparse.Action):  # pylint: disable=too-few-public-methods
    """Action to generate a default config file and exit."""

    def __init__(self, option_strings, dest, generate_arg, **kwargs):
        self.generate_arg = generate_arg
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        generate_config_and_save(self.generate_arg)
        parser.exit()
