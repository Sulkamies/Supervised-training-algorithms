Description of the experiment regarding the learned representation that improved noise-robustness is in "experiment".

Here are the different neural network architectures and supervised training algorithms used in my experiments on classification of MNIST handwritten digits. Everything except for the data fetching algorithm is self-implemented from scratch. The main focus of these projects was to learn the practical implementation of optimization algorithms and machine learning concepts, as well as to experiment with how learned representations could improve performance on image recognition tasks. 

"network_supervised.py" is a standard training algorithm for an MLP, designed for raw pixel data. This functions as a baseline model for classification accuracy. It is trained with mini-batch SGD with MSE as the loss function without any regularizer terms.

"network_supervised_latent.py" is a training algorithm for an MLP, where the inputs are embeddings of the raw data (transformed by an encoder). The goal is to predict the correct class from the embeddings of the data points. It is trained with mini-batch SGD with MSE, and there are no regularization terms used.

"network_embedding_prediction.py" is a training script for an MLP, where the inputs are the embeddings of the raw data. It is trained with mini-batch SGD with MSE as the loss function with no regularization term. The goal is to predict the embedding of the ideal version of the corresponding digit (for example, mapping an embedding of a distorted "4" to the embedding of a standard "4" digit). "network_embedding_prediction_regularized.py" is a modified version of this, which uses an experimental loss function. In addition to the MSE term with respect to the target embedding, the negative MSE terms with respect to every other target embedding are also summed (multiplied by a hyperparameter). Thus, the algorithm seeks to push the predicted embedding away from the other target embeddings, while trying to push it closer to the correct target embedding.

"network_final_component.py" is a version of "network_supervised_latent.py" that fits with a trained autoencoder and "network_embedding_prediction.py"/"network_embedding_prediction_regularized.py". It is the "final component" of the experimental architecture: Raw data is first transformed into the embedding space by an encoder. The embedding is then passed through the NN (trained in "network_embedding_prediction.py" or "network_embedding_prediction_regularized.py"), which seeks to map the embedding closer to the "ideal embedding" and further away from the embeddings of the incorrect digits. An NN is then trained in "network_final_component.py" to map this output to the correct label. This is trained with mini-batch SGD with MSE as the loss function and no regularization term.





