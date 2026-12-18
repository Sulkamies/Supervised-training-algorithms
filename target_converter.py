import torch
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import torch

target_photos = [
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\0_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\1_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\2_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\3_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\4_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\5_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\6_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\7_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\8_target.png',
    r'C:\Users\rekoy\OneDrive\Tiedostot\ML Models\Unsupervised learning experiments - self-supervised\Target images\9_target.png',
]

def converter(Y_matrix, device):    
    platonic_vectors = image_coding(target_photos, device)
    
    # Find the row index (0-9) where the '1' is located in each column; this creates a 1D tensor of length N
    class_indices = torch.argmax(Y_matrix, dim=0)
    
    # Extract the corresponding columns from the reference matrix 
    Y_transformed = platonic_vectors[:, class_indices]

    return Y_transformed


def image_coding(image_paths, device):

    # allocate the empty 784 x 10 matrix on active hardware
    reference_matrix = torch.zeros((784, 10), device=device)

    # Loop through the paths and index 'i' (0 through 9)
    for i, file_path in enumerate(image_paths):
        
        # Load, force grayscale and convert to NumPy
        img = Image.open(file_path).convert('L')
        img_matrix = np.array(img)
        
        # Normalize to [0.0, 1.0] and flatten into a 784-element vector
        vector_np = (img_matrix.astype(np.float32) / 255.0).reshape(784)
        
        # Convert to tensor and insert it directly into the i-th column of the matrix
        reference_matrix[:, i] = torch.tensor(vector_np, device=device)

    return reference_matrix



