import network_supervised_latent
import network_embedding_prediction
import network_embedding_prediction_regularized
import network_supervised
import network_final_component
import torch
import torch_directml
from data_fetch import load_mnist_for_sgd

# Hyperparameters
sig = 0.03         # Magnitude parameter for regularization for "network_embedding_prediction_regularized.py"
mbs = 128          # Mini-batch size
eta = 1.0           # Learning rate
epochs = 30

embedding_d = 784   # Dimension of the embedding space

std = 0             # The standard deviation for the noise added to the data
hardware = 'cpu'    # On which hardware (cpu or gpu) should the computation in pytorch take place


# Defines the hardware on which pytorch performs computation and where the trained parameters are unloaded
if hardware == 'gpu' :
    device = torch_directml.device() # Define the hardware location where the computation takes place

    # Fetch trained autoencoder parameters
    autoencoder_parameters = torch.load(r"C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Autoencoder_parameters\autoencoder_parameters_0.3_0.05_784_1024_5.pt", weights_only=False) 

    # Fetch trained model parameters
    model_parameters = torch.load(f'JEPA_parameters_1000.pt', weights_only=False) 
else : 
    device = torch.device(hardware) # Define the hardware location where the computation takes place

    # Fetch trained autoencoder parameters
    autoencoder_parameters = torch.load(r"C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Showcase\Supervised training algorithms\autoencoder_parameters_test.pt", map_location = "cpu", weights_only=False) 

    # Fetch trained model parameters
    model_parameters = torch.load(f'embedded_supervised_model_parameters_test.pt', map_location = "cpu", weights_only=False)
    

# Initiate data collection
training_data, test_data = load_mnist_for_sgd("mnist_matrix_format.pt", std, device)


# Extract the learned weights and biases of the autoencoder
trained_weights_autoencoder = [w.to(device) for w in autoencoder_parameters['weights']]
trained_biases_autoencoder = [b.to(device) for b in autoencoder_parameters['biases']]
trained_weights_model = [w.to(device) for w in model_parameters['weights']]
trained_biases_model = [b.to(device) for b in model_parameters['biases']]

# Loop for finding optimal hyperparameter values (grid search); runs a supervised training algorithm with different hyperparameter values and collects the results for each
for eta in [3.0] :
    tsr_data_matrix = []

    # Second loop for some other hyperparameter
    for i in range(1):

        # Initializes the network 
        ########################################################################################################

        # For supervised training with vanilla data
        #net_supervised = network_supervised.Network([784, 30, 10], device) 

        # For supervised training with data transformed by an encoder
        #net_supervised = network_supervised_latent.Network([embedding_d, 50, 10], device, 
        #                                                trained_weights_autoencoder, trained_biases_autoencoder)    

        # For supervised training with data taransformed by an encoder; goal is to predict the "platonic" (ideal) embeddings of the corresponding digits
        #net_embedding_prediction = network_embedding_prediction.Network([embedding_d, 30, embedding_d], device, 
        #                                                trained_weights_autoencoder, trained_biases_autoencoder)

        # Same as above but with experimental regularization
        #   net_embedding_prediction_regularized = network_embedding_prediction_regularized.Network([embedding_d, 30, embedding_d], device, 
        #                                                   trained_weights_autoencoder, trained_biases_autoencoder)

        # For supervised training for the model predicting correct labels from transformed embeddings; works currently only with embedding_d=784
        net_final_component = network_final_component.Network([784, 50, 10], device, trained_weights_autoencoder, trained_biases_autoencoder, trained_weights_model, trained_biases_model)

        ########################################################################################################

        # Initialize the training
        ########################################################################################################

        # For supervised training with vanilla data
        #net_supervised.SGD(training_data, test_data, epochs, mbs, eta)

        # For supervised training with data transformed by an encoder
        #net_supervised.SGD(training_data, test_data, epochs, mbs, eta)

        # For supervised training with data taransformed by an encoder; goal is to predict the "platonic" (ideal) embeddings of the corresponding digits
        #net_embedding_prediction.SGD(training_data, test_data, epochs, mbs, eta)

        # Same as above but with experimental regularization
        #net_embedding_prediction_regularized.SGD(training_data, epochs, mbs, eta, sig)        

        # For supervised training for the model predicting correct labels from transformed embeddings; works currently only with embedding_d=784
        net_final_component.SGD(training_data, test_data, epochs, mbs, eta)

        ########################################################################################################




