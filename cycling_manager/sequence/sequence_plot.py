import numpy as np
import matplotlib.pyplot as plt
import random

# Assuming tensor is a numpy array with shape (50, 21, 128, 128)
# If you don't have the tensor yet, here's how to create a mock one:
# tensor = np.random.random((50, 21, 128, 128))

def plot_random_images(tensor, num_images=4):
    """
    Plot random images from a tensor with shape (samples, timepoints, height, width)
    
    Parameters:
    tensor: numpy array with shape (samples, timepoints, height, width)
    num_images: int, number of images to plot (default: 4)
    """
    # Get tensor dimensions
    num_samples, num_timepoints, height, width = tensor.shape
    
    # Select random indices
    sample_indices = [random.randint(0, num_samples-1) for _ in range(num_images)]
    timepoint_indices = [random.randint(0, num_timepoints-1) for _ in range(num_images)]
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    # Plot each random image
    for i in range(num_images):
        sample_idx = sample_indices[i]
        timepoint_idx = timepoint_indices[i]
        
        # Get the image
        img = tensor[sample_idx, timepoint_idx]
        
        # Plot the image
        im = axes[i].imshow(img, cmap='viridis')
        axes[i].set_title(f"Sample {sample_idx}, Timepoint {timepoint_idx}")
        axes[i].axis('off')
    
    # Add a colorbar
    fig.colorbar(im, ax=axes, orientation='vertical', fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.show()
    
    # Return the selected indices for reference
    return list(zip(sample_indices, timepoint_indices))

# Example usage:
# tensor = np.random.random((50, 21, 128, 128))  # Example random tensor
# selected_indices = plot_random_images(tensor)
# print("Selected indices (sample, timepoint):", selected_indices)