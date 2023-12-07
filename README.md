![deepproteo-logo-removebg-preview.png](deepproteo-logo.png)

[![Supported Python Versions](https://shields.io/badge/python-3.9%20|%203.10%20|%203.11-blue)]()
[![Supported OS](https://shields.io/badge/platform-linux%20|%20macos%20(x64/arm)%20-%2387B)]()
## DeepProteo

DeepProteo is a modular framework for training neural network models to predict protein families based on their amino acid sequences.
The framework is designed to be modular and extensible, allowing users to easily add new models, 
train them, and evaluate their performance. All of these features are available through a command
line interface (CLI) and a Python API allowing users to easily integrate DeepProteo into their
existing workflows. Descriptions on how to use the CLI and API are provided below.

The module is designed around the [PFam](https://en.wikipedia.org/wiki/Pfam) database of protein 
families. The purpose of the PFam database is to provide a comprehensive and accurate classification
of protein families and domains. The process of classifying sequences manually is a laborious and
time consuming process, this is where DeepProteo comes in. 

Neural network models have shown great performance in the field of protein classification. Notably the [ProtCNN](https://www.biorxiv.org/content/10.1101/626507v3.full) architecture has shown great performance in the field.
DeepProteo implements a model inspired by the ProtCNN architecture as the default model, however because of the modular design of the framework, users can easily add their own models.


## Installation

DeepProteo can be installed by first cloning the repository and then installing the package using either `pip` or `Docker`. 
The following sections describe how to install the package using either method.

### Pip

It is recommended that you use a `pyenv` virtual environment to install the package. DeepProteo requires Python 3.9 or above.

```shell
git clone ****   <--- add link if shared or public
cd deepproteo
python -m venv venv
source venv/bin/activate
pip install -e .
```

To contribute to the development of DeepProteo, you can install the package in editable mode with the
development and test dependencies. This will install the testing environment and the pre-commit hooks.

```shell
pip install -e ".[dev,test]"
```

Run the following command in the root directory of the project to run the testing suite.

```shell
pytest
```

### Docker

DeepProteo can also be run using Docker. To build the Docker image, run the following command from the root of the repository.

```shell
docker build -t deepproteo-image .
```

To run the Docker image, run the following command.

```shell
docker run -i -t deepproteo-image /bin/bash
```
This will start a bash shell in the Docker container. You can then run the DeepProteo CLI commands as described below.


## Input Data

DeepProteo is primarily designed to be used with the PFam dataset that can be downloaded [here](https://www.kaggle.com/datasets/googleai/pfam-seed-random-split).
Out of the box DeepProteo will work with this dataset, and it will be automatically be picked up if placed in the ROOT directory of the project. The dataset path can also be specified in the `YAML` configuration for the pipeline you are using.
However the framework is designed to be modular and extensible, and can be used with any dataset and formatting by adding an appropriate `DataLoader` class.


## Main Components

The DeepProteo framework is constructed from a number of main components that are described below.

* `DataLoader` - The `DataLoader` class is responsible for loading the data from the input files and transforming it into a format that can be used by the model.
* `ProteinModel` - The `ProteinModel` class is the main model class that is used to construct the neural network model.
* `api` - The `api` contains the functions that are used to interact with the framework to enable a train or predict pipeline.
* `schema` - The `schema` completely defines the configuration of the classes in the framework that are used for the selected pipeline.

## CLI Usage

DeepProteo provides three main commands when used through the CLI: `dptokenize`, `dptrain`, `predict`. 

* `dptokenize` is used to generate a tokenization configuration of protein sequences and protein families that is used to transform the intput data into a format that can be used by the model.
* `dptrain` is used to train a `ProteinModel` model using a tokenized dataset.
* `predict` is used to predict the family of a protein sequence using a trained `ProteinModel` and evaluate the prediction quality.

A number of optional arguments are available for each command to allow users come limited customization (parameters such as `batch_size`). However, more advanced
and granular customization can be achieved by using `YAML` configuration.

### dptokenize

The `dptokenize` command is used to generate a tokenization configuration of protein sequences that
is used by the model. The command takes two arguments, the path to the file containing the
protein sequences, and the split to use (`train` or `test` for example). The command also takes a number of optional arguments that can be used to control
the tokenization process. The command outputs a tokenized dataset to the current working directory.

```shell
dptokenize [options] <data> <split>
```

#### Options

| Option            | Description                                                            |
|-------------------|------------------------------------------------------------------------|
| `--out-file`      | The path to the output file to store the configuration in `JSON` format. |
| `--vocab-exclude` | A list of tokens to exclude from the vocabulary in the format `A,B,C`. |


### dptrain

The `dptrain` command is used to train a `ProteinModel`. The command takes two arguments, the tokenization config, and the model `YAML` config. The command also takes a number of optional arguments that can be used to control the training process. The command saves a trained model and associated configuration files to the `models_and_configs/` and specified subdirectory allowing training results to be reproducible.
The training of the model is also monitored by `Tensorboard` and the logs are saved to the `tensorboard_logs/` directory and subdirectory with the optionally specified output name.

```shell
dptrain [options] <tokenization-config> <model-config>
```

#### Options

| Option                 | Description                                                                                                                                             |
|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-g\--generate-config` | Flag to generate the default model config.                                                                                                              |
| `-o\--out-name`        | The name of the directory to save the trained model, and the corresponding configuration files. If not provided the current date and time will be used. |
| `-e\--epochs`          | The number of epochs to train the model for.                                                                                                            |
| `-bs\--batch-size`     | The batch size to use during training.                                                                                                                  |
| `-v\--verbosity`       | The verbosity level to use during training.                                                                                                             |

The model config is a `YAML` configuration file that completely defines the `ProteinModel` and how to train it. Adjusting the config allows fine grained and easy control over the train pipeline. The following is an example of a model config that completely defines the default ProtCNN `baseline-model` implemented in DeepProteo. 
This default configuration file can be generated using the `--generate-config` flag.

```yaml
input_name: sequence
model:
  conv_out_channels: 128
  max_pool_size: 3
  res_kernel_size: 3
output_name: target
train:
  batch_size: 64
  early_stopping_config:
    min_delta: 0.0001
    monitor: val_loss
    patience: 10
  epochs: 400
  reduce_lr_on_plateau_config:
    factor: 0.5
    monitor: val_loss
    patience: 5
  shuffle_buffer_size: 10000
  steps_per_epoch: 50
  tensorboard_log_dir: /Users/tomcarter/instadeep/deepproteo/src/../tensorboard_logs
  use_early_stopping: true
  use_reduce_lr_on_plateau: true
  validation_steps: 10
train_data_loader:
  data_path: /Users/tomcarter/instadeep/deepproteo/src/../random_split
  max_len: 120
  split: train
valid_data_loader:
  data_path: /Users/tomcarter/instadeep/deepproteo/src/../random_split
  max_len: 120
  split: dev
weight_classes: false
```

### dppredict

The `dppredict` command is used to predict the protein family from a set of amino acid sequences using a trained `ProteinModel`. The command also evaluates the prediction quality. 
The command takes three arguments, the tokenization config, the prediction and evaluation `YAML` config, and the trained model. The command also takes a number of optional arguments that can be used to control the prediction process. 
The command outputs predictions as `CSV` files to `preds_and_eval` directory and the name specified subdirectory along with the evaluation metrics saved as a `JSON`.

```shell
dppredict [options] <tokenization-config> <prediction-config> <model>
```

#### Options

| Option              | Description                                                                                                                  |
|---------------------|------------------------------------------------------------------------------------------------------------------------------|
| `-o\--out-name`     | The name of the directory to save the predictions and evaluation metrics. By default the current date and time will be used. |
| `-bs\--batch-size`  | The batch size to use during prediction.                                                                                     |
| `-n\--num-samples`  | The number of samples from the associated dataset to use during prediction.                                                  |


The prediction config is a `YAML` file that completely defines the prediction and evaluation process. Adjusting the config allows fine grained and easy control over the predict and evaluate pipeline and the evaluation metrics used. 
The following is an example of a prediction config which can be generated using the `--generate-config` flag.

```yaml
batch_size: 10000
data_loader:
  data_path: /Users/tomcarter/instadeep/deepproteo/src/../random_split
  max_len: 120
  split: test
metrics:
  categorical_accuracy:
    name: categorical_accuracy
  pr_auc:
    name: precision_recall_auc
    num_thresholds: 200
  precision:
    name: precision
    top_k: 10
  recall:
    name: recall
    top_k: 10
  roc_auc:
    name: roc_auc
    num_thresholds: 200
```

## API Usage

DeepProteo can also be used through the Python API. The API provides a number of functions, classes and schemas that can be used to train and evaluate models.
This allows users to easily integrate DeepProteo into their existing workflows and software.
The following sections describe the main classes and functions provided by the API.

### Schema

Each of the steps in the DeepProteo pipeline is configured using configuration classes that define the schema of the objects at each step. For example the `ProteinModelConfig()` fully defines the construction of a `ProteinModel`. The schema is defined and validated using the `pydantic` library. This approach allows for new features to be easily added to the package in a modular way. The following section gives an example schema skeleton that could be added to expand on the reported metrics in the `predict` stage.

```python
from typing import Optional

from pydantic import BaseModel, Field

class MyCustomMetric(BaseModel):
    name: str = Field(..., description="The name of the metric.")
    parameter_1: float = Field(..., description="The parameter1 value of the metric.")
    parameter_2: Optional[float] = Field(None, description="The parameter2 value of the metric.")

```

### ProteinModel

The `ProteinModel` class is the main class used in DeepProteo. The class is used to define any models that are trained to predict protein families.
This allows the user to easily define their own model architectures and it them with DeepProteo. The class is a subclass of `keras.Model` and therefore any set of layers defined using the `keras.layers.Layer` API can be used with the DeepProteo `ProteinModel`.
The following code snippet shows how to define a `ProteinModel` containing a custom model architecture.

```python
import tensorflow as tf
from deepproteo.model import ProteinModel

class MyCustomModel(tf.keras.layer.Layer):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.flatten = tf.keras.layers.Flatten()
        self.dense = tf.keras.layers.Dense(num_classes, activation="softmax")

    def call(self, inputs):
        x = self.flatten(inputs)
        return self.dense(x)
        
my_protein_model = ProteinModel(
    model=MyCustomModel(num_classes=10),
    name="my_protein_model",
    input_name="sequence",
    input_data_shape=(120, 22),
    output_name="target"
)
```

The custom model can then be trained using the `train` method of the `api` or using the `dptrain` CLI command and adjusting the model config accordingly.

### Train

The DeepProteo API also provides a `train` function that can be used to train a `ProteinModel`. The function takes a `ProteinModel` instance, a tokenized dataset, and a number of optional arguments that can be used to control the training process. The function outputs a trained model and associated configuration files to the specified directory, the training of the model is also monitored by `Tensorboard` and the logs are saved to a directory with the same name.

```python
from deepproteo.api import train

train(
    config=ProteinModelConfig(),
    logs_dir="logs",
    tokenization_config=tokenization_config,
    verbosity=1
)
```

## Predict and Evaluate

The DeepProteo API also provides a `predict_evaluate` function that can be used to predict the family of a protein sequence using a trained `ProteinModel` and evaluate the prediction quality. The function takes a `ProteinModel` instance, a tokenized dataset, and a number of optional arguments that can be used to control the prediction process. The function outputs predictions as `CSV` files to the specified directory along with the evaluation metrics saved as a `JSON`.
The following code snippet shows how to use the `predict_evaluate` function inside your own Python code with the custom metric defined in the previous section.

```python
def predict_evaluate(
    model=my_protein_model,
    config=PredictEvaluateConfig(my_custom_metric=MyCustomMetricConfig()),
    tokenization_config=tokenization,
    batch_size=64,
    output_path="output_dir",
    num_samples=10000,
)
```

## Hyperparameter Tuning

DeepProteo provides a jupyter notebook that can be used to tune the hyperparameters of a `ProteinModel`. The tuninig uses the `Ray Tune` library and the `Ax` hyperparameter optimization library to perform the optimization. 
The notebook can be found in `hyperopt/deepproteo-hyperopt.py`. An example hyperparameter optimization has been pre-run in the notebook and the results can be found in `hyperopt/results.csv`.

To perform a custom hyperparameter optimization the user can define a custom `train_evaluate` function that takes in the parameters to be optimized and creates and trains a `ProteinModel`. 
The parameters to optimize are returned as a dictionary. The following code snippet shows an example of a `train_evaluate` function that can be used to optimize the `batch_size` parameter with `validation_accuracy` as the objective metric.

```python
import json

from deepproteo.api import train
from deepproteo.schema import ProteinModelConfig, TrainConfig

# load the tokenization config you want to use
with open("../default-tokenization.json", "r", encoding="utf-8") as file:
    tokenization_config = json.load(file)

def train_evaluate(parameterization):

    # setup model configuration based on parameterization
    batch_size = parameterization.pop("batch_size")
    train_config = TrainConfig(batch_size=batch_size)
    model_config = ProteinModelConfig(
        train_config=train_config,
        )

    trained_model = train(config=model_config, logs_dir="my_model", tokenization_config=tokenization_config)

    # select final value of val_accuracy
    validation_accuracy = trained_model.history.history['val_categorical_accuracy'][-1]
    
    return dict(
        validation_accuracy=validation_accuracy,
    )
```

The parameter space can then be defined and passed into the ray tune `tune.run` function along with the number of trials. The following code snippet shows how to define the parameter space as a list of dictionaries.


```python
parameterization = [{"name": "batch_size", "type": "choice", "values": [16, 32, 64, 128, 256, 512], "value_type": "int"}]
```

Any parameter of the `ProteinModel` that is exposed in the `ProteinModelConfig` can be easily optimized using this method.


## Dependencies

Below are the minimum dependencies required to run DeepProteo. Dependencies without a version do not have a strict requirement. A strict list of stable requirements can be found in `stable_requirements.txt`

| Package                                               | Version                              |
|-------------------------------------------------------|--------------------------------------|
| [Ax-platform](https://ax.dev/)                        |                                      |
| [juptyer](https://jupyter.org/)                       |                                      |
| [numpy](https://numpy.org/)                           |                                      |
| [pandas](https://pandas.pydata.org/)                  |                                      |
| [tensorboard](https://www.tensorflow.org/tensorboard) |                                      |
| [tensorflow](https://www.tensorflow.org/)             | `>=2.14`                             |
| [pydantic](https://pydantic-docs.helpmanual.io/)      | `<2`                                  |
| [PyYAML](https://pyyaml.org/)                         |                                      |
| [ Ray](https://docs.ray.io/en/latest/)                |    |
