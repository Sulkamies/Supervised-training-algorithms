import torch
import torch_directml

def encoder(trained_weights, trained_biases, X) :
    z = torch.matmul(trained_weights, X) + trained_biases
    h = sigmoid(z) # Computes the latent representation of the datapoint

    return h

# computes the output of a single neuron
def sigmoid(z):
    return torch.sigmoid(z)

