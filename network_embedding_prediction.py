#Libraries
import torch
from encoder import encoder
from target_converter import converter
from error import representation_error 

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
    def SGD(self, training_data, test_data, epochs, mini_batch_size, eta):
        X_train, Y_train = training_data
        X_test, Y_test = test_data
        n = X_train.shape[1]

        # Transform every digit to their "platonic" (ideal) form
        Y_train = converter(Y_train, self.device)
        Y_test = converter(Y_test, self.device)

        # optimization loop
        for j in range(epochs):
            print("Epoch")

            # Generate a random permutation of column indices
            permutation = torch.randperm(n, device=self.device)

            # Slice contiguous mini-batches from the matrix
            for k in range(0, n, mini_batch_size):

                batch_indices = permutation[k : k + mini_batch_size]

                # Extracts a (784, mini_batch_size) matrix
                mini_batch_X = X_train[:, batch_indices]
                mini_batch_Y = Y_train[:, batch_indices]

                # Compute latent representation for the data
                latent_mini_batch_X = encoder(self.latent_weights, self.latent_biases, mini_batch_X)
                latent_mini_batch_Y = encoder(self.latent_weights, self.latent_biases, mini_batch_Y)

                # Pass the matrix to update function
                self.update_mini_batch(latent_mini_batch_X, latent_mini_batch_Y, eta)

            # Conducts Frobenius norm -test after each epoch
            test_framework = representation_error(self.weights, self.biases, self.latent_weights, self.latent_biases, test_data, Y_test)
            test_result = test_framework.test()

            print(test_result.item())

            # Checks if the average "distance" in the embedding space of the inputs and the ideal targets is small enough, and saves the parameters
            if (test_result.item() <= 130) :
                # Save the parameters into a Python dictionary
                parameters_dict = {
                    'weights': self.weights,
                    'biases': self.biases
                }

                # Save as a binary PyTorch file
                torch.save(parameters_dict, f'embedded_supervised_model_parameters_test.pt')
                print("Parameters saved successfully!")

                break

    # update weights and biases with respect to a given mini-batch
    def update_mini_batch(self, latent_X_batch, latent_Y_batch, eta): 
        nabla_b, nabla_w = self.backprop(latent_X_batch, latent_Y_batch)

        m = latent_X_batch.shape[1]
        self.weights = [w - (eta/m)*nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta/m)*nb for b, nb in zip(self.biases, nabla_b)]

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
        # cost_derivative compares the (784, m) output against the (784, m) input X
        delta = self.cost_derivative(activations[-1], latent_Y) * sigmoid_prime(zs[-1])

        # Sum delta across the batch dimension to keep the bias gradient shape (784, 1)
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