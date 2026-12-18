#Libraries
import random
import torch
import torch_directml
from error import accuracy_final_component
from encoder import encoder
from multilayer_encoder import multilayer_encoder

# defines the networks structure
class Network:
    def __init__(self, sizes, device, latent_weights1, latent_biases1, latent_weights2, latent_biases2):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.device = device

        # Randomize classification model parameters
        self.biases = [torch.randn(y, 1, device = device) for y in sizes[1:]]
        self.weights = [torch.randn(y, x, device = device) for x, y in zip(sizes[:-1], sizes[1:])]

        # Fetch encoder parameters
        self.latent_weights1 = latent_weights1[0]
        self.latent_biases1 = latent_biases1[0]     
        self.latent_weights2 = latent_weights2
        self.latent_biases2 = latent_biases2

    # trains the model with mini-batch SGD
    def SGD(self, training_data, test_data, epochs, mini_batch_size, eta):
        X_train, Y_train = training_data
        n = X_train.shape[1]

        tsr_data_matrix = []

        # optimization loop
        for j in range(epochs):
            # Generate a random permutation of column indices
            permutation = torch.randperm(n, device=self.device)

            # Slice contiguous mini-batches from the shuffled matrix
            for k in range(0, n, mini_batch_size):

                batch_indices = permutation[k : k + mini_batch_size]

                # This extracts a (784, mini_batch_size) matrix 
                mini_batch_X = X_train[:, batch_indices]
                mini_batch_Y = Y_train[:, batch_indices]

                # Computes the latent representation for the data 
                latent_mini_batch_X = multilayer_encoder(self.latent_weights1, self.latent_biases1, self.latent_weights2, self.latent_biases2, mini_batch_X)

                # Pass the matrix directly to update function
                self.update_mini_batch(latent_mini_batch_X, mini_batch_Y, eta)

            # test on test set after each epoch
            testing_framework = accuracy_final_component(self.weights, self.biases, self.latent_weights1, self.latent_biases1, self.latent_weights2, self.latent_biases2, test_data)
            test_result = testing_framework.test(j)

            tsr_data_matrix.append(test_result)


            #print(test_training_result)
            print(test_result)

        #return tsr_data_matrix
            #if test_result >= 0.95 :
            #    # Pack the parameters into a Python dictionary
            #    parameters_dict = {
            #        'weights': self.weights,
            #        'biases': self.biases
            #    }
#
            #    # Save as a binary PyTorch file
            #    torch.save(parameters_dict, f'model_parameters.pt')
            #    print("Parameters saved successfully!")
#
            #    return True

    # update weights and biases with respect to a given mini-batch
    def update_mini_batch(self, X_batch, Y_batch, eta): 
        nabla_b, nabla_w = self.backprop(X_batch, Y_batch)

        m = X_batch.shape[1]
        self.weights = [w - (eta/m)*nw for w, nw in zip(self.weights, nabla_w)]
        self.biases  = [b - (eta/m)*nb for b, nb in zip(self.biases, nabla_b)]

    # performs backpropagation
    def backprop(self, X, Y):
        nabla_b = [torch.zeros(b.shape, device = self.device) for b in self.biases]
        nabla_w = [torch.zeros(w.shape, device = self.device) for w in self.weights]

        activation = X
        activations = [X]
        zs = []

        # Forward propagation
        for b, w in zip(self.biases, self.weights):
            z = torch.matmul(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)  

        # Back-propagation

        # Output-layer
        delta = self.cost_derivative(activations[-1], Y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = torch.sum(delta, dim=1, keepdim=True)
        nabla_w[-1] = torch.matmul(delta, activations[-2].T)

        # Subsequent layers
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)

            delta = torch.matmul(self.weights[-l+1].T, delta) * sp
            nabla_b[-l] = torch.sum(delta, dim=1, keepdim=True) 
            nabla_w[-l] = torch.matmul(delta, activations[-l-1].T) 

        return (nabla_b, nabla_w)

    def cost_derivative(self, output_activations, Y):
        return output_activations - Y


# Other functions
 
# computes the output of a single neuron
def sigmoid(z):
    return torch.sigmoid(z)

# computes the derivative of the sigmoid function
def sigmoid_prime(z):
    return torch.sigmoid(z) * (1 - torch.sigmoid(z))