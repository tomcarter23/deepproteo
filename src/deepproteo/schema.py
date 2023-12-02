# pylint: disable=too-few-public-methods
import pydantic


class TrainConfig(pydantic.BaseModel):
    """Configuration object used when training the ProteinModel to training data.

    Attributes:
        batch_size (int): batch_size used during training. Default 64.
        epochs (int): number of epochs to train for. Default 400.
    """

    batch_size: int = pydantic.Field(ge=1, default=64, description="Training batch size.")
    epochs: int = pydantic.Field(
        ge=1,
        default=400,
        description="Number of epochs to train for. If EarlyStopping callback is used "
        "during training this is the maximum number of epochs that will be trained for.",
    )

    class Config:  # pylint: disable=missing-class-docstring
        """ensures that properties are validated on re-assignment."""

        validate_assignment = True
