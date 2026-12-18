#Libraries
import random
import torch
import torch_directml
from encoder import encoder
from target_converter import converter
from Y_shuffler import shuffler

# defines the networks structure
class Network:
    def __init__(self, sizes, device, latent_weights, latent_biases):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.device = device

        self.biases = [torch.randn(y, 1, device = device) for y in sizes[1:]]
        self.weights = [torch.randn(y, x, device = device) for x, y in zip(sizes[:-1], sizes[1:])]
        
        self.latent_weights = latent_weights[0]
        self.latent_biases = latent_biases[0]

    # trains the model with mini-batch SGD
    def SGD(self, training_data, epochs, mini_batch_size, eta, sig):
        X_train, Y_labels = training_data
        n = X_train.shape[1]

        # Transform every digit to their platonic form
        Y_train = converter(Y_labels, self.device)

        # optimization loop
        for j in range(epochs):
            # Generate a random permutation of column indices
            permutation = torch.randperm(n, device=self.device)

            # Slice contiguous mini-batches from the shuffled matrix
            for k in range(0, n, mini_batch_size):

                batch_indices = permutation[k : k + mini_batch_size]

                # Extracts a (784, mini_batch_size) matrix 
                mini_batch_X = X_train[:, batch_indices]
                mini_batch_Y = Y_train[:, batch_indices]
                mini_batch_Y_labels = Y_labels[:, batch_indices]

                # Compute latent representation for the data
                latent_mini_batch_X = encoder(self.latent_weights, self.latent_biases, mini_batch_X)
                latent_mini_batch_Y = encoder(self.latent_weights, self.latent_biases, mini_batch_Y)

                # Pass the matrix to update function
                self.update_mini_batch(latent_mini_batch_X, latent_mini_batch_Y, mini_batch_Y_labels, eta, sig)

            print("Epoch done")

        # Save the parameters into a Python dictionary
        parameters_dict = {
            'weights': self.weights,
            'biases': self.biases
        }

        # Save as a binary PyTorch file
        torch.save(parameters_dict, f'JEPA_parameters_60_60_regularized_0.03.pt')
        print("Parameters saved successfully!")

    # update weights and biases with respect to a given mini-batch
    def update_mini_batch(self, latent_X_batch, latent_Y_batch, Y_labels, eta, sig): 
        nabla_b, nabla_w = self.backprop(latent_X_batch, latent_Y_batch)

        m = latent_X_batch.shape[1]
        self.weights = [w - (eta/m)*nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta/m)*nb for b, nb in zip(self.biases, nabla_b)]

        # Loops over all possible configurations of target labels 
        for i in range(9) :
            Y_labels = shuffler(Y_labels)
            Y_train = converter(Y_labels, self.device)
            latent_Y_batch = encoder(self.latent_weights, self.latent_biases, Y_train)

            nabla_b, nabla_w = self.backprop(latent_X_batch, latent_Y_batch)

            m = latent_X_batch.shape[1]
            self.weights = [w + sig * (eta/m)*nw for w, nw in zip(self.weights, nabla_w)]
            self.biases = [b + sig * (eta/m)*nb for b, nb in zip(self.biases, nabla_b)]

    # performs backpropagation
    def backprop(self, latent_X, latent_Y):
        nabla_b = [torch.zeros(b.shape, device = self.device) for b in self.biases]
        nabla_w = [torch.zeros(w.shape, device = self.device) for w in self.weights]

        activation = latent_X
        activations = [latent_X]
        zs = []

        # Forward propagation
        for b, w in zip(self.biases, self.weights):
            z = torch.matmul(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)  

        # Back-propagation

        # Output-layer
        delta = self.cost_derivative(activations[-1], latent_Y) * sigmoid_prime(zs[-1])

        nabla_b[-1] = torch.sum(delta, dim=1, keepdim=True)

        # Matrix multiplication implicitly sums the outer products across all m samples
        nabla_w[-1] = torch.matmul(delta, activations[-2].T)

        # Subsequent layers
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)

            delta = torch.matmul(self.weights[-l+1].T, delta) * sp
            nabla_b[-l] = torch.sum(delta, dim=1, keepdim=True) 
            nabla_w[-l] = torch.matmul(delta, activations[-l-1].T) 

        return (nabla_b, nabla_w)

    def cost_derivative(self, output_activations, latent_Y):
        return output_activations - latent_Y


# Other functions
 
# computes the output of a single neuron
def sigmoid(z):
    return torch.sigmoid(z)

# computes the derivative of the sigmoid function
def sigmoid_prime(z):
    return torch.sigmoid(z) * (1 - torch.sigmoid(z))