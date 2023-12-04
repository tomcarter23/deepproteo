from typing import Any, Dict

import tensorflow as tf
from tensorflow import keras

from deepproteo.data_loader import DataLoader
from deepproteo.schema import PredictEvaluateConfig, ProteinModelConfig


def train(
    config: ProteinModelConfig,
    logs_dir: str,
    tokenization_config: Dict[str, Any],
    verbosity: int = 2,
) -> keras.Model:
    """Train a model to predict protein sequences.

    Args:
        config (ProteinModelConfig): Configuration object that can be used to configure and
        train the ProteinModel.
        logs_dir (str): The naming of the subdirectory to save the
        tensorboard logs. i.e. './tensorboard_logs/{logs_dir}'.
        tokenization_config (Dict[str, Any]): Configuration object that can be used
        to define the tokenization of the protein sequences.
        verbosity (int, optional): The verbosity level of the training. Defaults to None.
    """

    data_loader_train = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.train_data_loader.get_kwargs(),
        load_class_weight=config.weight_classes,
    )

    data_loader_valid = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.valid_data_loader.get_kwargs(),
    )

    tf_dataset = (
        data_loader_train.get_tf_dataset()
        .shuffle(config.train.shuffle_buffer_size)
        .repeat()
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

    callbacks = []
    if config.train.use_early_stopping:
        callbacks.append(
            keras.callbacks.EarlyStopping(**config.train.early_stopping_config.get_kwargs())
        )

    if config.train.use_reduce_lr_on_plateau:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                **config.train.reduce_lr_on_plateau_config.get_kwargs()
            )
        )

    callbacks.append(
        keras.callbacks.TensorBoard(
            log_dir=f"{config.train.tensorboard_log_dir}/{logs_dir}",
            histogram_freq=0,
        )
    )

    # Train model
    prot_model.fit(
        tf_dataset,
        validation_data=tf_dataset_valid,
        epochs=config.train.epochs,
        steps_per_epoch=config.train.steps_per_epoch,
        validation_steps=config.train.validation_steps,
        callbacks=callbacks,
        verbose=verbosity,
    )

    return prot_model


def predict_evaluate(
    model: keras.Model,
    config: PredictEvaluateConfig,
    tokenization_config: Dict[str, Any],
    batch_size: int = 32,
    verbosity: int = 2,
    num_samples: int = -1,
) -> Dict[str, Any]:
    """Predict and evaluate the model on the given data_loader.

    Args:
        model (keras.Model): The model to evaluate.
        config (PredictEvaluateConfig): Configuration object that can be used to configure.
        predict and evaluate the model.
        tokenization_config (Dict[str, Any]): Configuration object that can be used
        to define the tokenization of the protein sequences.
        batch_size (int, optional): The batch size to use for the evaluation. Defaults to 32.
        verbosity (int, optional): The verbosity level of the evaluation. Defaults to 2.
        num_samples (int, optional): The number of data to use for the evaluation.
        Defaults to -1 which will use the whole dataset.
    """

    data_loader = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.data_loader.get_kwargs(),
    )

    tf_dataset_predict = (
        data_loader.get_tf_dataset()
        .take(num_samples)
        .batch(batch_size)
        .prefetch(tf.data.experimental.AUTOTUNE)
    )

    tf_dataset_evaluate = (
        data_loader.get_tf_dataset()
        .take(num_samples)
        .batch(batch_size)  # .prefetch(tf.data.experimental.AUTOTUNE),
    )

    # Predict model
    predictions = model.predict(
        tf_dataset_predict,
        verbose=verbosity,
    )

    # Compile model with new metrics
    model.compile(
        loss=model.loss,
        metrics=model.metrics
        + config.metrics.get_metrics(num_labels=len(tokenization_config["fam2label"])),
    )

    # Evaluate model
    eval_metrics = model.evaluate(
        tf_dataset_evaluate,
        verbose=verbosity,
    )

    # Convert predictions to class labels
    predictions = tf.argmax(predictions[model.output_name], axis=1).numpy()

    label2fam = {v: k for k, v in tokenization_config["fam2label"].items()}

    # Convert class labels to family names
    predictions = [label2fam[p] for p in predictions]

    return {
        "eval_metrics": eval_metrics,
        "predictions": predictions,
    }
