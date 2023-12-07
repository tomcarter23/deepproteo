# Discussion

This file contains a discussion around the project, including information around what was done, design choices that were made, results from the hyperparameter tuning, and next steps that I would take to improve the project. 

## Project Setup

The project was setup as a python package. The main configuration for the package can be found in the `pyproject.toml` file.
Here, dependencies are specified, along with the project name and version. Three main dependency groups are defined:

- `default`: Contains the dependencies required to run the software which are installed with `pip install -e .`.
- `dev`: Contains the dependencies required to develop the software which are installed with `pip install -e ".[dev]"`.
- `test`: Contains the dependencies required to run the tests which are installed with `pip install -e ".[test]"`.

`Pre-commit` was set up to run a series of checks on the code before it is committed. These automatically ensure good code quality and readability. These checks include:

- `black`: Checks that the code is formatted according to the specified style.
- `isort`: Checks that the imports are sorted according to the isort code style.
- `mypy`: Checks that the code is typed correctly.
- `pylint`: Checks that the code follows the PEP8 style guide.
- A number of other checks for code formatting. 


## Documentation

The code is written with documentation in mind. All functions and classes are documented using docstrings. This makes it easy to generate documentation using tools like Sphinx as a next step.
The `README.md` provides a high level overview of how to use the project, including the CLI tools and API. 
The documentation could be improved by adding dedicated turotials on how to use different features such as adding a custom model etc.

## Switching to Tensorflow

The original implementation of the model provided was done in PyTorch. However, I decided to reimplement the model in Tensorflow for a few reasons:

- I personally have much more experience with Tensorflow. This made the implementation and debugging process much faster.
- I have worked with other aspects of Tensorflow in the past, such as their data loading pipelines, model regularization, and training loops. This made it easier for me to implement these aspects of the project.
- Tensorflow has a lot of data vidualization tools that are very useful for debugging. For example, Tensorboard is a great tool for visualizing the training process and model performance. 
- Tensorflow has a nice utility for evaluating models on test data. This made it easy to evaluate the model on the very large datasets using batching and their build in metrics.

The model is reimplemented in the `ProtCNN` class in `layers/prot_cnn.py`. The model architecture was validated against the PyTorch version provided by comparing the underlying shapes of the tensors in each model layer. 

## Software Design

The software is designed to be modular and extensible. Each module is independent, and all components are linked together when forming a pipeline in either of the `train` or `predict_evaluate` functions in the `deepproteo.api`. 

### Layout

The main components of the software are:

- `layers/`: Contains the model architecture. The model architecture is composed of a series of layers, each of which is implemented as a `tf.keras.layers.Layer` subclass. The `ProtCNN` contains multiple `ResidualBlock` layers, which are composed of multiple `Conv1D` layers.  
- `data_loader/`: Contains the data loading and preprocessing code. The data is loaded using `tf.data.Dataset` objects which are efficient at shuffling, batching and prefetching data. The data loader included is designed around the dataset provided. However, to enable the use of a dataset in a different format another `DataLoader` class could easily be created.
- `model/`: Contains the `ProteinModel` class which is responsible for handling the inputs and outputs of the model, along with the train, test and evaluation loops.
- `utils.py`: Contains utility functions for the software.
- `api.py`: Contains the `train` and `predict_evaluate` functions which are used to train and evaluate the model. The api allows for the user to integrate `DeepProteo` into their own codebase. The api is also used by the CLI tool to train and evaluate models.
- `cli/`: Contains the CLI tools for training and evaluating models, and generating tokenization configurations.
- `schema.py`: Contains the schema for the configuration files used by the CLI tools and the api. The schema fully defines all the parameters that can be used to configure the model, data loading and training process. The schema is created using `pydantic` which allows for easy validation of the configuration files.

### Testing

The software is tested using the `pytest` library. The tests can be found in the main `src/` directory and in the `tests/` directory. The tests are split into two main categories:

- `unit`: Contains unit tests for the individual components of the software such as functions. These tests are placed alongsize the components they are testing. For example, the `layers/` directory contains unit tests for the layers.
- `integration`: Contains integration tests for the software. These tests are placed in the `tests/` directory. These tests test the software as a whole, and are used to ensure that the software is working as expected and components are interacting correctly.

Where relevant useful tests use the `hypothesis` library to generate test cases, and mocking is used to isolate components from each other.

## Hyperparameters

Training an optimal machine learning model often revolves around choosing the correct hyperparameters. The following lists the hyperparameters that were either chosen or exposed to the user through the model `schema`.
Some of these hyperparameters were tuned in the hyperparameter tuning process, while others were chosen based on previous experience.

### Training Hyperparameters

A number of choices were made around the training of the model. These were to improve model performance, ensure results are reproducible, and to make the training process more efficient.

- The default `batch_size` for the model was increased to 64 compared to 1 that was used int the provided notebook. Using a batch size of 1 can lead to noisy gradients and slow training. A batch size of 64 introduces the concept of "mini-batches" which are more stable and efficient to train.
- The `ADAM` optimizer was used instead of `SGD`. `ADAM` is a more modern optimizer that is more efficient and stable than `SGD`. It introduces the concept of "momentum" which helps the model converge faster. The learning rate was also reduced to 0.001 from 0.01. This was done to prevent the model from diverging.
- Two learning rate schedulers (`callbacks` in Tensorflow) were introduced, `ReduceLROnPlateau` and `EarlyStopping`. These are used to reduce the learning rate when the model performance plateaus, and to stop training when the model performance stops improving. This allows for more efficient training, helps prevent overfitting, and allows for consistent results between trainings by ensuring the model reaches the same minima each time.
- The training data was shuffled using the `tf.data.Dataset.shuffle` API. A buffer size of 10000 was used as a compromise between shuffling the whole dataset and no shuffling. Shuffling with a buffer allows for fast training with a large dataset. Seeing as the training dataset was already selected using a random split, shuffling the whole dataset is not necessary and a buffer size of 10000 seemed sufficient.
- The `weight_classes` parameter was added to the `schema`. This allows for the user to weight the loss function based on the class distribution of the training data. This is useful when the training data is classes are very imbalanced, as is the case with the provided dataset. The weights are calculated as the inverse of the class frequency.

### Model Hyperparameters

A number of hyperparameters around the model architecture were exposed to the user through the `schema`.  These include:

- The `conv_out_channels` parameter was added that controls the number of output channels of the convolutional layers in the `ProtCNN` model. The number of output channels has a direct correlation to the number of features that the model can extract from a protein sequence. 
- The `max_pool_size` parameter was added that controls the size of the max pooling layers in the `ProtCNN` model.
- The `res_kernel_size` parameter was added that controls the size of the convolutional kernels in the `ProtCNN` model.

More parameters could be added going forward that would be interesting to investigate, such as the number of `ResidualBlock` layers, the number of `Conv1D` layers in each `ResidualBlock`.
These were not investigated in this project due to time constraints as larger models would take significantly longer to train.

## Hyperparamter Tuning

Hyperparameter tuning was conducted using the Ray Tune library. This library provides state-of-the-art hyperparameter tuning algorithms.

The notebook that was used to tune the hyperparameters can be found in `hyperopt/deepproteo-hyperopt.ipynb`. The notebook was run on a Google Colab instance with a Nvidia T4 GPU. The notebook was run for 20 trials, with the learning rate schedulers defined above to ensure fair comparison between trials. 
20 trials was chosen in the interest of time, however in the real setting the number of trials would be increased along with the number of hyperparameters. Ray Tune allows for the nice configuration of hyperparameter across multiple machines and GPUs, which would be used in a real setting to speed up the hyperparameter tuning process.
The algorithm chosen works in two stages, first it randomly samples the hyperparameter space using the `SOBOL` algorithm. After the initial search the algorithm uses a bayesian optimization algorithm to refine the hyperparameters based on the results of the initial search.
A `pdf` of the hyperparameter tuning notebook that was run can be found in `hyperopt/deepproteo-hyperopt.pdf`, it includes some plots indicating the results of the hyperparameter tuning.

The hyperparameters that were tuned were:

- `conv_out_channels`: The number of output channels of the convolutional layers in the `ProtCNN` model.
- `max_pool_size`: The size of the max pooling layers in the `ProtCNN` model.
- `kernel_size`: The size of the convolutional kernels in the `ProtCNN` model.
- `batch_size`: The batch size used to train the model.
- `weight_classes`: Whether to weight the loss function based on the class distribution of the training data.

The results of the hyperparameter tuning can be found in the `hyperopt/results/` directory. The best model was found to have the following hyperparameters:

- `conv_out_channels`: 109
- `max_pool_size`: 5
- `res_kernel_size`: 4
- `batch_size`: 256
- `weight_classes`: False

The best model was then used to predict the labels of the whole test dataset and the prediction performance was evaluated using the `dppredict` CLI tool. The resulting dataset is not included in the repository due to it's size, however the evaluation results can be found in `preds_and_eval/best-model/eval_metrics.json'. The results are as follows:

- `categorical_accuracy`: 0.981
- `roc_auc`: 0.723
- `precision_recall_auc`: 0.713
- `precision`: 0.993
- `recall`: 0.976

This is in contrast to the results of reimplemented baseline model which were:

- `categorical_accuracy`: 0.971
- `roc_auc`: 0.718
- `precision_recall_auc`: 0.698
- `precision`: 0.994
- `recall`: 0.960

As can be seen, a modest improvement is made when using the best model found by the hyperparameter tuning process. The `categorical_accuracy` is improved by `0.010`, the `roc_auc` is improved by `0.005`, the `precision_recall_auc` is improved by `0.015`, the `precision` is worsened by `0.001`, and the recall is improved by `0.016`.
It should be noted that if the hyperparameter optimization included model architecture hyperparameters, such as the number of `ResidualBlock` layers, the number of `Conv1D` layers in each `ResidualBlock`, etc. then the improvement could likely be more significant. However, these were not investigated in the interest of time.

The `evaluation` results of the best and baseline model can be found in `preds_and_eval/best-model/eval_metrics.json` and `preds_and_eval/baseline-model/eval_metrics.json` respectively.

For extra information I have included a screenshot of the tensorboad logs of the `best-model` training. This screenshot can also be found in `models_and_configs/best-model/tensorboard-logs.png`. 
It can be seen that the loss and accuracy curves of the train and validation datasets are similar and not diverging, indicating that the model is not overfitting.
You can also see that the learning rate is decaying as expected, which improves the performance of the model, prevents overfitting and allows the model to converge to an optimal minima. 

![tensorboard-logs.png](models_and_configs%2Fbest-model%2Ftensorboard-logs.png)

The configuration files that train the best and baseline models can be found in `models_and_configs/best-model/` and `models_and_configs/baseline-model/` respectively. The configuration files can be used to re-train the models using the `dptrain` CLI tool.

As a sanity check I recreated the plot of `# Families` vs `Family size` that was provided in the notebook. I plot this distribution for the `test` dataset and the predictions of the `best-model` on the `test` dataset. The plot can be found in `preds_and_eval/best-model/family_size_distribution.png` and is shown below. 

![family_sizes_test_preds.png](preds_and_eval%2Fbest-model%2Ffamily_sizes_test_preds.png)

As can be seen, the distribution of the `predictions` is very similar to the distribution of the `test` dataset, this is emphasized with the `Ratio` bar that I have included on the plot. 
To the far right of the plot, where family sizes are large, the model performs exceptionally well. This is to be expected because the most training data is available for these families. Predictions are still good for families with smaller sizes, however the model does not perform quite as well. This is likely due to the relative lack of training data for these families.

As part of the next steps, plots like the one shown above could be auto generated when predicting labels with a model using the `dppredict` CLI tool. This would allow for a more in depth analysis of the model performance.
These could automatically be published to a dashboard using `Plotly`.

## Future Work

There are a number of areas that could be worked on to improve the `DeepProte` package. These include:

- More in depth evaluation, potentially including plotting certain metrics and distributions that compare the test data labels to the predictions. This would allow for a more in depth analysis of the model performance.
  - Plots could be generated using the `dppredict` CLI tool using `Plotly` allowing for the creation of interactive plots and dashboards.
- Completely different model architecture could be investigaed such as `Transformer` models. These models have been shown to be very effective in NLP tasks and could be applied to protein sequences. The new model architecture could easily be integrated into the `DeepProteo` package through the `ProteinModel` API as demonstrated in the `README.md`.
- More hyperparameters could be exposed to the user through the `schema` allowing for more control over the model architecture and better hyperparameter tuning results.
- If the package were to be hosted, shared, and controbuted to by different users then it would be worthwhile setting up a CI/CD pipeline to ensure that the package is always in a working state. This could be done using `GitHub Actions`. Aspects that I would set up include linting, unit tests, and integration tests, nightly builds, and automatic deployment.
- Automatic monitoring of production models could be setup. Results could be logged to a database and visualized using a dashboard. This would allow for easy monitoring of the model performance and ensure that models do not regress over time.
- A more in depth documentation could be created laying out the API and how to use the package. This include tutorials on using the CLI and API. The API docs could be autogenerated using `Sphinx`.
