import torch
import torch_directml

def multilayer_encoder(trained_weights1, trained_biases1, trained_weights2, trained_biases2, X) :
    z = torch.matmul(trained_weights1, X) + trained_biases1
    h = sigmoid(z)

    z = torch.matmul(trained_weights2[0], h) + trained_biases2[0]
    h = sigmoid(z)
    z = torch.matmul(trained_weights2[1], h) + trained_biases2[1]
    h = sigmoid(z)

    return h

# computes the output of a single neuron
def sigmoid(z):
    return torch.sigmoid(z)
