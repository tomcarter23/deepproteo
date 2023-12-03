from typing import Any, Dict

import tensorflow as tf
from tensorflow import keras

from deepproteo.data_loader import DataLoader
from deepproteo.schema import ProteinModelConfig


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
    )

    data_loader_valid = DataLoader(
        word2id=tokenization_config["word2id"],
        fam2label=tokenization_config["fam2label"],
        **config.valid_data_loader.get_kwargs(),
        load_class_weight=config.weight_classes,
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
