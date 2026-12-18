import torch
from encoder import encoder
from multilayer_encoder import multilayer_encoder

# For computing accuracies for models

# For computing basic accuracy of supervised trained model
class accuracy_supervised:
    def __init__(self, trained_weights, trained_biases, test_data):
        self.trained_weights = trained_weights
        self.trained_biases = trained_biases
        self.X, self.Y = test_data

    # Computes the output of the network 
    def feedforward(self):
        h = self.X
        for b, w in zip(self.trained_biases, self.trained_weights):
            h = sigmoid(torch.matmul(w, h) + b)
        return h

    # performs testing on whole test set
    def test(self, i) :        
        # Computes the output of the network
        output_matrix = self.feedforward()
        
        # Find the index of the highest activation for each column
        predictions = torch.argmax(output_matrix, dim=0)
        
        # Find the true class integers 
        true_labels = torch.argmax(self.Y, dim=0)

        # Creates a boolean tensor with 1 indicating correct classification and 0 incorrect
        correct_predictions = (predictions == true_labels)
        
        # Sum the True values
        s = correct_predictions.sum().item()
        
        # Calculate total samples and failures
        total_samples = self.Y.shape[1]

        # For storing the images which the algorithm failed to identify
        #if (s / total_samples >= 0.94) :
        #    failed_images_indices = []
        #    for i, k in enumerate(correct_predictions) :
        #        if k == 0:
        #            failed_images_indices.append(i)
#
        #    failed_images_X = torch.stack([self.X[:, i] for i in failed_images_indices], dim=1)
        #    failed_images_Y = torch.stack([self.Y[:, i] for i in failed_images_indices], dim=1)
#
        #    iteration(failed_images_X, failed_images_Y)
                
        return s / total_samples      

class accuracy_supervised_latent:
    def __init__(self, trained_weights, trained_biases, latent_trained_weights, latent_trained_biases, test_data):
        self.trained_weights = trained_weights
        self.trained_biases = trained_biases
        self.latent_weights = latent_trained_weights
        self.latent_biases = latent_trained_biases
        self.X, self.Y = test_data

    # computes the output of the network 
    def feedforward(self):
        h = encoder(self.latent_weights, self.latent_biases, self.X)

        for b, w in zip(self.trained_biases, self.trained_weights):
            h = sigmoid(torch.matmul(w, h) + b)
        return h

    # performs testing on whole test set
    def test(self, i) :        
        # Computes the output of the network
        output_matrix = self.feedforward()
        
        # Find the index of the highest activation for each column
        predictions = torch.argmax(output_matrix, dim=0)
        
        # Find the true class integers 
        true_labels = torch.argmax(self.Y, dim=0)

        # Creates a boolean tensor with 1 indicating correct classification and 0 incorrect
        correct_predictions = (predictions == true_labels)
        
        # Sum the True values
        s = correct_predictions.sum().item()
        
        # Calculate total samples and failures
        total_samples = self.Y.shape[1]

        # For storing the images which the algorithm failed to identify
        #if (s / total_samples >= 0.94) :
        #    failed_images_indices = []
        #    for i, k in enumerate(correct_predictions) :
        #        if k == 0:
        #            failed_images_indices.append(i)
#
        #    failed_images_X = torch.stack([self.X[:, i] for i in failed_images_indices], dim=1)
        #    failed_images_Y = torch.stack([self.Y[:, i] for i in failed_images_indices], dim=1)
#
        #    iteration(failed_images_X, failed_images_Y)
                
        return s / total_samples    

class representation_error:
    def __init__(self, trained_weights, trained_biases, latent_trained_weights, latent_trained_biases, test_data, Y_labels):
        self.trained_weights = trained_weights
        self.trained_biases = trained_biases
        self.X, self.Y = test_data
        self.latent_platonic_vectors = Y_labels

        self.latent_trained_weights = latent_trained_weights
        self.latent_trained_biases = latent_trained_biases

    # computes the output of the network 
    def feedforward(self):
        h = encoder(self.latent_trained_weights, self.latent_trained_biases, self.X)

        for b, w in zip(self.trained_biases, self.trained_weights):
            h = sigmoid(torch.matmul(w, h) + b)
        return h

    # performs testing on whole test set
    def test(self) :        
        s = 0

        # Get the (10, N) matrix of continuous float activations
        output_matrix = self.feedforward()
        target_matrix = encoder(self.latent_trained_weights, self.latent_trained_biases, self.latent_platonic_vectors)

        return torch.linalg.norm(target_matrix - output_matrix)

class accuracy_final_component:
    def __init__(self, trained_weights, trained_biases, latent_trained_weights1, latent_trained_biases1, latent_trained_weights2, latent_trained_biases2, test_data):
        self.trained_weights = trained_weights
        self.trained_biases = trained_biases
        self.X, self.Y = test_data

        self.latent_trained_weights1 = latent_trained_weights1
        self.latent_trained_biases1 = latent_trained_biases1
        self.latent_trained_weights2 = latent_trained_weights2
        self.latent_trained_biases2 = latent_trained_biases2

    # computes the output of the network 
    def feedforward(self):
        h = multilayer_encoder(self.latent_trained_weights1, self.latent_trained_biases1, self.latent_trained_weights2, self.latent_trained_biases2, self.X)
        #h = encoder(self.latent_trained_weights1, self.latent_trained_biases1, self.X)

        for b, w in zip(self.trained_biases, self.trained_weights):
            h = sigmoid(torch.matmul(w, h) + b)
        return h

    # performs testing on whole test set
    def test(self, i) :        
        # (10, N) matrix of continuous float activations
        output_matrix = self.feedforward()

        # Find predicted and true class indices for each column
        predictions = torch.argmax(output_matrix, dim=0)
        true_labels = torch.argmax(self.Y, dim=0)

        # Create a boolean tensor for correct predictions 
        correct_predictions = (predictions == true_labels)
        
        # Sum the True values to get the total number of successes
        s = correct_predictions.sum().item()
        
        # Calculate total samples and failures
        total_samples = self.Y.shape[1]
        
        return s / total_samples      

# computes the output of a single neuron
def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))