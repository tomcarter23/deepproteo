# pylint: disable=too-few-public-methods
from typing import Any, Dict, List, Optional, Tuple

import pydantic
from tensorflow import keras

from .layer import ProtCNN
from .model import ProteinModel
from .utils import get_project_root

PROJECT_ROOT = get_project_root()


class ReduceLROnPlateauConfig(pydantic.BaseModel):
    """Configuration object used for reduce learning rate on plateau callback.

    Attributes:
        factor (float): factor by which the learning rate will be reduced. new_lr = lr * factor.
        patience (int): number of epochs with no improvement
        after which learning rate will be reduced.
        monitor (str): quantity to be monitored.
    """

    factor: float = pydantic.Field(
        ge=0.0,
        default=0.5,
        description="Factor by which the learning rate will be reduced. new_lr = lr * factor.",
    )
    patience: int = pydantic.Field(
        ge=1,
        default=5,
        description="Number of epochs with no improvement after"
        " which learning rate will be reduced.",
    )
    monitor: str = pydantic.Field(default="val_loss", description="Quantity to be monitored.")

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_kwargs(self) -> Dict[str, Any]:
        """Returns a dictionary of the configuration object."""
        return self.dict()


class EarlyStoppingConfig(pydantic.BaseModel):
    """Configuration object used for early stopping callback.

    Attributes:
        patience (int): number of epochs to wait before stopping.
        min_delta (float): minimum change in monitored quantity to qualify as improvement.
        monitor (str): quantity to be monitored.
    """

    patience: int = pydantic.Field(
        ge=1, default=10, description="Number of epochs to wait for improvement before stopping."
    )
    min_delta: float = pydantic.Field(
        ge=0.0,
        default=1e-4,
        description="Minimum change in monitored quantity to qualify as improvement.",
    )
    monitor: str = pydantic.Field(default="val_loss", description="Quantity to be monitored.")

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_kwargs(self) -> Dict[str, Any]:
        """Returns a dictionary of the configuration object."""
        return self.dict()


class TrainConfig(pydantic.BaseModel):
    """Configuration object used when training the ProteinModel to training data.

    Attributes:
        batch_size (int): batch_size used during training. Default 64.
        shuffle_buffer_size (int): size of shuffle buffer. Default 10000.
        epochs (int): number of epochs to train for. Default 400.
        steps_per_epoch (int): number of steps per epoch. Default 50.
        validation_steps (int): number of validation steps. Default 50.
    """

    batch_size: int = pydantic.Field(ge=1, default=64, description="Training batch size.")
    shuffle_buffer_size: int = pydantic.Field(
        ge=1, default=10000, description="Size of shuffle buffer."
    )
    epochs: int = pydantic.Field(
        ge=1,
        default=400,
        description="Number of epochs to train for.",
    )
    steps_per_epoch: int = pydantic.Field(
        ge=1, default=50, description="Number of steps per epoch."
    )
    validation_steps: int = pydantic.Field(
        ge=1, default=10, description="Number of validation steps."
    )
    tensorboard_log_dir: str = pydantic.Field(
        default=f"{PROJECT_ROOT}/../tensorboard_logs",
        description="Directory to save tensorboard logs.",
    )
    use_early_stopping: bool = pydantic.Field(
        default=True, description="Whether to use early stopping callback."
    )
    early_stopping_config: EarlyStoppingConfig = pydantic.Field(
        default_factory=EarlyStoppingConfig, description="Early stopping configuration."
    )
    use_reduce_lr_on_plateau: bool = pydantic.Field(
        default=True, description="Whether to use reduce learning rate on plateau callback."
    )
    reduce_lr_on_plateau_config: ReduceLROnPlateauConfig = pydantic.Field(
        default_factory=ReduceLROnPlateauConfig,
        description="Reduce learning rate on plateau configuration.",
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True


class DataLoaderConfig(pydantic.BaseModel):
    """Configuration object used when loading data to train the ProteinModel.

    Attributes:
        max_len: Maximum length of the sequences.
        data_path: Path to the data to load.
        split: The split to load.
    """

    max_len: int = pydantic.Field(ge=1, default=120, description="Maximum length of the sequences.")
    data_path: str = pydantic.Field(description="Path to the data to load.")
    split: str = pydantic.Field(description="The split to load.")

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_kwargs(self) -> Dict[str, Any]:
        return {
            "max_len": self.max_len,
            "data_path": self.data_path,
            "split": self.split,
        }


class ProtCNNConfig(pydantic.BaseModel):
    """Configuration object used when configuring the ProteinModel.

    Attributes:
        conv_out_channels: Number of output channels of the convolutional layers.
    """

    conv_out_channels: int = pydantic.Field(
        ge=1, default=128, description="Number of output channels of the convolutional layers."
    )
    res_kernel_size: int = pydantic.Field(
        ge=2, le=10, default=3, description="Kernel size to use in the residual layers."
    )
    max_pool_size: int = pydantic.Field(
        ge=2, le=5, default=3, description="Pool size to use in the max pooling layer."
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_model(self, num_classes: int) -> ProtCNN:
        return ProtCNN(
            conv_out_channels=self.conv_out_channels,
            num_classes=num_classes,
            res_kernel_size=self.res_kernel_size,
            max_pool_size=self.max_pool_size,
        )


class ProteinModelConfig(pydantic.BaseModel):
    """Configuration object used when configuring the ProteinModel.

    Attributes:
        train_data_loader: Configuration for the training data loader.
        valid_data_loader: Configuration for the validation data loader.
        train: Configuration for the training procedure.
        input_name: Name of the input layer.
        output_name: Name of the output layer.
    """

    model: ProtCNNConfig = pydantic.Field(default_factory=ProtCNNConfig)
    input_name: str = pydantic.Field(default="sequence", description="Name of the input layer.")
    output_name: str = pydantic.Field(default="target", description="Name of the output layer.")
    weight_classes: bool = pydantic.Field(
        default=False, description="Whether to weight the classes by 1/frequency."
    )
    train_data_loader: DataLoaderConfig = pydantic.Field(
        default_factory=lambda: DataLoaderConfig(
            data_path=f"{PROJECT_ROOT}/../random_split", split="train"
        )
    )
    valid_data_loader: DataLoaderConfig = pydantic.Field(
        default_factory=lambda: DataLoaderConfig(
            data_path=f"{PROJECT_ROOT}/../random_split", split="dev"
        )
    )
    train: TrainConfig = pydantic.Field(default_factory=TrainConfig)

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_model(self, input_data_shape: Tuple[int, ...], num_classes: int) -> ProteinModel:
        return ProteinModel(
            model=self.model.get_model(num_classes=num_classes),
            input_name=self.input_name,
            input_data_shape=input_data_shape,
            output_name=self.output_name,
        )


class RocAucMetricConfig(pydantic.BaseModel):
    """Configuration object used when configuring the ROCAUCMetric.

    Attributes:
        name: Name of the metric.
        num_thresholds: Number of thresholds to use to calalculate the ROC AUC.
    """

    name: str = pydantic.Field(default="roc_auc", description="Name of the metric.")
    num_thresholds: int = pydantic.Field(
        default=200, description="Number of thresholds to use to calalculate the ROC AUC."
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metric(self, num_labels: int) -> keras.metrics.Metric:
        return keras.metrics.AUC(
            curve="ROC",
            name=self.name,
            num_thresholds=self.num_thresholds,
            num_labels=num_labels,
            multi_label=True,
        )


class PrAucMetricConfig(pydantic.BaseModel):
    """Configuration object used when configuring the PrAucMetric.

    Attributes:
        name: Name of the metric.
        num_thresholds: Number of thresholds to use to calalculate the PR AUC.
    """

    name: str = pydantic.Field(default="precision_recall_auc", description="Name of the metric.")
    num_thresholds: int = pydantic.Field(
        default=200, description="Number of thresholds to use to calalculate the PR AUC."
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metric(self, num_labels: int) -> keras.metrics.Metric:
        return keras.metrics.AUC(
            curve="PR",
            name=self.name,
            num_thresholds=self.num_thresholds,
            num_labels=num_labels,
            multi_label=True,
        )


class PrecisionMetricConfig(pydantic.BaseModel):
    """Configuration object used when configuring the PrecisionMetric.

    Attributes:
        name: Name of the metric.
        top_k: Top-k predictions to consider when calculating precision.
    """

    name: str = pydantic.Field(default="precision", description="Name of the metric.")
    top_k: Optional[int] = pydantic.Field(
        default=None, description="The top-k predictions to consider when calculating precision"
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metric(self) -> keras.metrics.Metric:
        return keras.metrics.Precision(name=self.name, top_k=self.top_k)


class RecallMetricConfig(pydantic.BaseModel):
    """Configuration object used when configuring the RecallMetric.

    Attributes:
        name: Name of the metric.
        top_k: Top-k predictions to consider when calculating recall.
    """

    name: str = pydantic.Field(default="recall", description="Name of the metric.")
    top_k: Optional[int] = pydantic.Field(
        default=None, description="The top-k predictions to consider when calculating recall"
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metric(self) -> keras.metrics.Metric:
        return keras.metrics.Recall(name=self.name, top_k=self.top_k)


class CategoricalAccuracyMetricConfig(pydantic.BaseModel):
    """Configuration object used when configuring the CategoricalAccuracyMetric.

    Attributes:
        name: Name of the metric.
    """

    name: str = pydantic.Field(default="categorical_accuracy", description="Name of the metric.")

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metric(self) -> keras.metrics.Metric:
        return keras.metrics.CategoricalAccuracy(name=self.name)


class MetricsConfig(pydantic.BaseModel):
    """Configuration object used when configuring the metrics.

    Attributes:
        roc_auc: Configuration for the ROC AUC metric.
        pr_auc: Configuration for the PR AUC metric.
        precision: Configuration for the precision metric.
        recall: Configuration for the recall metric.
    """

    categorical_accuracy: CategoricalAccuracyMetricConfig = pydantic.Field(
        default_factory=CategoricalAccuracyMetricConfig
    )
    roc_auc: RocAucMetricConfig = pydantic.Field(default_factory=RocAucMetricConfig)
    pr_auc: PrAucMetricConfig = pydantic.Field(default_factory=PrAucMetricConfig)
    precision: PrecisionMetricConfig = pydantic.Field(default_factory=PrecisionMetricConfig)
    recall: RecallMetricConfig = pydantic.Field(default_factory=RecallMetricConfig)

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True

    def get_metrics(self, num_labels: int) -> List[keras.metrics.Metric]:
        return [
            self.categorical_accuracy.get_metric(),
            self.roc_auc.get_metric(num_labels=num_labels),
            self.pr_auc.get_metric(num_labels=num_labels),
            self.precision.get_metric(),
            self.recall.get_metric(),
        ]


class PredictEvaluateConfig(pydantic.BaseModel):
    """Configuration object used when configuring the predict and evaluate functions.

    Attributes:
        data_loader: Configuration for the data loader.
        metrics: Configuration for the metrics.
        batch_size: Batch size to use for prediction.
    """

    batch_size: int = pydantic.Field(default=10000, description="Batch size to use for prediction.")
    metrics: MetricsConfig = pydantic.Field(default_factory=MetricsConfig)
    data_loader: DataLoaderConfig = pydantic.Field(
        default_factory=lambda: DataLoaderConfig(
            data_path=f"{PROJECT_ROOT}/../random_split", split="test"
        )
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True
