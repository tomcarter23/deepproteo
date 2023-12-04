import os
import pathlib
import warnings


def get_project_root() -> pathlib.Path:
    """Returns project root folder."""
    return pathlib.Path(__file__).parent.parent


def apply_third_party_warnings_env_var() -> None:
    """Apply third party warnings using environment variable."""

    if os.environ.get("DEEPPROTEO_THIRD_PARTY_WARNINGS", "off").lower() != "on":
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        tf.get_logger().setLevel("ERROR")
        tf.autograph.set_verbosity(0)
        tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

        for module in ["tensorflow", "keras"]:
            warnings.filterwarnings("ignore", module=module, append=True)
        warnings.filterwarnings("ignore", category=FutureWarning)

        import absl.logging  # pylint: disable=import-outside-toplevel

        absl.logging.set_verbosity(absl.logging.ERROR)
