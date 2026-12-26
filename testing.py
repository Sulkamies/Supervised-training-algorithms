import error
import torch
import torch_directml
from data_fetch import load_mnist_for_sgd
from pathlib import Path

# Hyperparameters

std = 0.3           # The standard deviation for the noise added to the data (0.0 or 0.3 to redo the experiment)
hardware = 'cpu'    # On which hardware (cpu or gpu) should the computation in pytorch take place


# Defines the hardware on which pytorch performs computation and where the trained parameters are unloaded
if hardware == 'gpu' :
    device = torch_directml.device() # Define the hardware location where the computation takes place
else : 
    device = torch.device(hardware) # Define the hardware location where the computation takes place



# Initiate data collection
training_data, test_data = load_mnist_for_sgd("mnist_matrix_format.pt", std, device)

sum = 0
for i in range(10) : 
    
    # For baseline models, trained with normalized data
    ########################################################################################################

    script_dir_model = Path(__file__).resolve().parent
    file_path_model = script_dir_model / "Baseline model parameters" / f"baseline_model_parameters[{i}].pt"

    model_parameters = torch.load(file_path_model, map_location = "cpu", weights_only=False)

    trained_weights_model = [w.to(device) for w in model_parameters['weights']]
    trained_biases_model = [b.to(device) for b in model_parameters['biases']]

    testing = error.accuracy_supervised(trained_weights_model, trained_biases_model, test_data)            

    test_result = testing.test()
    print(test_result)
    sum = sum + test_result

    ########################################################################################################
print(f"average: {sum / 10}")

sum = 0
for i in range(10) : 
    # Models trained with optimal embeddings
    ########################################################################################################

    script_dir_model = Path(__file__).resolve().parent
    file_path_model = script_dir_model / "Optimal model parameters" / f"optimal_model_parameters[{i}].pt"

    model_parameters = torch.load(file_path_model, map_location = "cpu", weights_only=False)
    autoencoder_parameters = torch.load("optimal_autoencoder_parameters_kl_test_$1.2_$0.6.pt", map_location = "cpu", weights_only=False)

    trained_weights_model = [w.to(device) for w in model_parameters['weights']]
    trained_biases_model = [b.to(device) for b in model_parameters['biases']]
    trained_weights_autoencoder = [w.to(device) for w in autoencoder_parameters['weights']][0]
    trained_biases_autoencoder = [b.to(device) for b in autoencoder_parameters['biases']][0]

    testing = error.accuracy_supervised_latent(trained_weights_model, trained_biases_model, 
                                               trained_weights_autoencoder, trained_biases_autoencoder, test_data)

    test_result = testing.test()
    print(test_result)
    sum = sum + test_result

    ########################################################################################################
print(f"average: {sum / 10}")
