import torch
import torch.nn.functional as F

def shift_indices(indices_tensor):
    shifted_tensor = (indices_tensor + 1) % 10
    
    return shifted_tensor

def shuffler (Y_matrix) :
    # 1. Get the 1D tensor of length N (requires dim=0)
    # Then immediately shift it using your function
    target_indices = shift_indices(torch.argmax(Y_matrix, dim=0))
    
    # 2. Generate the one-hot encoding, cast to floats, and transpose
    new_Y_matrix = F.one_hot(target_indices, num_classes=10).float().T

    
    return new_Y_matrix





