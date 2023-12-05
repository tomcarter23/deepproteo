![deepproteo-logo-removebg-preview.png](deepproteo-logo.png)

## DeepProteo

DeepProteo is a modular framework for training neural network models to predict protein families.
The framework is designed to be modular and extensible, allowing users to easily add new models, 
train them, and evaluate their performance. All of these features are available through a command
line interface (CLI) and a Python API allowing users to easily integrate DeepProteo into their
existing workflows. 

The module is designed around the [PFam](https://en.wikipedia.org/wiki/Pfam) database of protein 
families that is experimental biologists researching specific proteins. Models trained using DeepProteo
can be used to predict the family of a protein based on its amino acid sequence.

## Installation

DeepProteo can be installed by first cloning the repository and then installing the package using `pip`. 
It is recommended that you use a `pyenv` virtual environment to install the package.

```shell
git clone ****   <--- add link if shared
cd deepproteo
python -m venv venv
source venv/bin/activate
pip install -e .
```

To contribute to the development of DeepProteo, you can install the package in editable mode with the
development and test dependencies.

```shell
pip install -e ".[dev,test]"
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


## CLI Usage

DeepProteo provides three main commands when used through the CLI: `dptokenize`, `dptrain`, `predict`. 

* `dptokenize` is used to generate a tokenization configuration of protein sequences that
* `dptrain` is used to train a `ProteinModel` model using a tokenized dataset.
* `predict` is used to predict the family of a protein sequence using a trained `ProteinModel` and evaluate the prediction quality.

A number of optional arguments are available for each command to allow users customization. However more advanced
customization can be achieved by using `YAML` configuration.

### dptokenize

The `dptokenize` command is used to generate a tokenization configuration of protein sequences that
is used by the model. The command takes two arguments, the path to the file containing the
protein sequences, and the split to use (`train` or `test` for example). The command also takes a number of optional arguments that can be used to control
the tokenization process. The command outputs a tokenized dataset to the current working directory
with the same name as the input file but with the extension `.tokenized`.

```shell
dptokenize [options] <data> <split>
```

#### Options

| Option            | Description                                                            |
|-------------------|------------------------------------------------------------------------|
| `--out-file`         | The path to the output file to store the configuration in `JSON` format. |
| `--vocab-exclude` | A list of tokens to exclude from the vocabulary in the format `A,B,C`. |


### dptrain

The `dptrain` command is used to train a `ProteinModel`. The command takes two arguments, the tokenization config, and the model `YAML` config. The command also takes a number of optional arguments that can be used to control the training process. The command outputs a trained model and associated configuration files to the specified directory, the training of the model is also monitored by `Tensorboard` and the logs are saved to a directory with the same name.

```shell
dptrain [options] <tokenization-config> <model-config>
```

#### Options

| Option                 | Description                                                                                                                                        |
|------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| `-g\--generate-config` | Flag to generate the default model config.                                                                                                         |
| `-o\--out-name`        | The name of the directory to save the trained model, and the corresponding configuration files. By default the current date and time will be used. |
| `-e\--epochs`          | The number of epochs to train the model for.                                                                                                       |
| `-bs\--batch-size`     | The batch size to use during training.                                                                                                             |
| `-v\--verbosity`       | The verbosity level to use during training.                                                                                                        |

### predict

The `predict` command is used to predict the family of a protein sequence using a trained `ProteinModel` and evaluate the prediction quality. The command takes three arguments, the tokenization config, the prediction and evaluation `YAML` config, and the trained model. The command also takes a number of optional arguments that can be used to control the prediction process. The command outputs predictions as `CSV` files to the specified directory along with the evaluation metrics saved as a `JSON`.

```shell
predict [options] <tokenization-config> <prediction-config> <model>
```

#### Options

| Option              | Description                                                                                                                  |
|---------------------|------------------------------------------------------------------------------------------------------------------------------|
| `-o\--out-name`     | The name of the directory to save the predictions and evaluation metrics. By default the current date and time will be used. |
| `-bs\--batch-size`  | The batch size to use during prediction.                                                                                     |
| `-n\--num-samples`  | The number of samples from the associated dataset to use during prediction.                                                  |


## Dependencies

Below are the minimum dependencies required to run the SDK.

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
