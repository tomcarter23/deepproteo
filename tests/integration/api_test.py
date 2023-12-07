import os
import shutil
import pydantic
import math
import tensorflow as tf

from deepproteo.api import predict_evaluate, train
from deepproteo.schema import PredictEvaluateConfig, DataLoaderConfig, ProteinModelConfig, TrainConfig
from deepproteo.utils import get_project_root
from deepproteo.layer import SimpleModel
from deepproteo.model import ProteinModel


TEST_DATA_PATH = get_project_root() / "../tests/test_data"


def test_train_api():
    """Test train api works as expected with a simple model."""

    simple_model = SimpleModel(
        num_classes=10,
    )

    test_model = ProteinModel(
        model=simple_model,
        input_name="sequence",
        output_name="target",
        input_data_shape=(120, 5),
    )

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    tokenization_config = {
        "word2id": word2id,
        "fam2label": fam2label,
    }

    data_loader_config = DataLoaderConfig(
        word2id=word2id,
        fam2label=fam2label,
        max_len=120,
        data_path=str(TEST_DATA_PATH),
        split="partition1",
    )

    class TestModelConfig(pydantic.BaseModel):
        """Mocked model config."""

        num_classes: int = pydantic.Field(..., ge=1)
        def get_model(self, num_classes: int):
            return test_model

    config = ProteinModelConfig(
        model=TestModelConfig(num_classes=10),
        train_data_loader=data_loader_config,
        valid_data_loader=data_loader_config,
        train=TrainConfig(
            epochs=1,
        )
    )

    logs_dir_name = "tmp_output"

    trained_model = train(
        config=config,
        logs_dir=logs_dir_name,
        tokenization_config=tokenization_config,
    )

    shutil.rmtree(get_project_root() / "../tensorboard_logs" / logs_dir_name)

    assert trained_model.history.history["loss"][0] > 0.0
    assert trained_model.history.history["loss"][0] != float("inf")
    assert trained_model.history.history["loss"][0] != float("-inf")
    assert not math.isnan(trained_model.history.history["loss"][0])

    assert trained_model.history.history["categorical_accuracy"][0] > 0.0
    assert trained_model.history.history["categorical_accuracy"][0] != float("inf")
    assert trained_model.history.history["categorical_accuracy"][0] != float("-inf")
    assert not math.isnan(trained_model.history.history["categorical_accuracy"][0])

    assert trained_model.history.history["val_loss"][0] > 0.0
    assert trained_model.history.history["val_loss"][0] != float("inf")
    assert trained_model.history.history["val_loss"][0] != float("-inf")
    assert not math.isnan(trained_model.history.history["val_loss"][0])

    assert trained_model.history.history["val_categorical_accuracy"][0] > 0.0
    assert trained_model.history.history["val_categorical_accuracy"][0] != float("inf")
    assert trained_model.history.history["val_categorical_accuracy"][0] != float("-inf")
    assert not math.isnan(trained_model.history.history["val_categorical_accuracy"][0])


def test_predict_evaluate_api():
    """Test predict evaluate api works as expected with a simple model."""

    simple_model = SimpleModel(
        num_classes=3,
    )

    test_model = ProteinModel(
        model=simple_model,
        input_name="sequence",
        output_name="target",
        input_data_shape=(120, 5),
    )

    word2id = {"<pad>": 0, "<unk>": 1, "A": 2, "B": 3, "C": 4}
    fam2label = {"<unk>": 0, "PF03965.16": 1, "PF08512.12": 2}

    tokenization_config = {
        "word2id": word2id,
        "fam2label": fam2label,
    }

    data_loader_config = DataLoaderConfig(
        word2id=word2id,
        fam2label=fam2label,
        max_len=120,
        data_path=str(TEST_DATA_PATH),
        split="partition1",
    )

    config = PredictEvaluateConfig(data_loader=data_loader_config)

    temp_out_dir = "../tmp_output"

    os.makedirs(temp_out_dir, exist_ok=True)

    metrics = predict_evaluate(
        model=test_model,
        config=config,
        tokenization_config=tokenization_config,
        output_path=temp_out_dir,
        num_samples=10,
    )

    assert os.path.exists(os.path.join(temp_out_dir, "preds_000000.csv"))

    shutil.rmtree(temp_out_dir)

    assert "categorical_accuracy" in metrics["eval_metrics"]
    assert "roc_auc" in metrics["eval_metrics"]
    assert "precision_recall_auc" in metrics["eval_metrics"]
    assert "precision" in metrics["eval_metrics"]
    assert "recall" in metrics["eval_metrics"]
