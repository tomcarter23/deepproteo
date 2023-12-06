# Discussion

This file contains a discussion around the project, including information around what was done, design choices that were made and next steps. 

## Switching to Tensorflow

The original implementation of the model was done in PyTorch. However, I decided to reimplement the model in Tensorflow for a few reasons:

- I personally have much more experience with Tensorflow than PyTorch. This made the implementation and debugging process much faster.
- I have worked with other aspects of Tensorflow in the past, such as their data loading pipelines, model regularization, and training loops. This made it easier for me to implement these aspects of the model.
- Tensorflow has a lot of data vidualization tools that are very useful for debugging. For example, Tensorboard is a great tool for visualizing the training process and model performance. 
- Tensorflow has a nice utility for evaluating models on test data. This made it easy to evaluate the model on the very large datasets using batching.

The model is reimplemented in the `ProtCNN` class in `layers/prot_cnn.py`. The model architecture was validated against the PyTorch version provided by comparing the underlying shapes of the tensors in each model layer. 

## Software Design

The software is designed to be modular and extensible. Each module is independent, and all components are linked together to forma pipeline in either of the `train` or `predict_evaluate` functions in the `deepproteo.api`. 
The main components of the software are:

- `layers/`: Contains the model architecture. The model architecture is composed of a series of layers, each of which is implemented as a `tf.keras.layers.Layer` subclass. The `ProtCNN` contains multiple `ResidualBlock` layers, which are composed of multiple `Conv1D` layers.  
- `data_loader/`: Contains the data loading and preprocessing code. The data is loaded using `tf.data.Dataset` objects which are efficient at shuffling, batching and prefetching data.
- `model/`: Contains the `ProteinModel` class which is responsible for handling the inputs and outputs of the model, along with the train, test and evaluation loops.
- `utils/`: Contains utility functions for training, testing and evaluating the model.
- `api.py`: Contains the `train` and `predict_evaluate` functions which are used to train and evaluate the model. The api allows for the user to integration `DeepProteo` into their own codebase. The api is also used by the CLI tool to train and evaluate models.
- `cli/`: Contains the CLI tools for training and evaluating models, and generating tokenization configurations.


