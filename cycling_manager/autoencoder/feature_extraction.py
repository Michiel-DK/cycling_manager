import os
import numpy as np
from keras.models import load_model

def extract_features_for_lstm(encoder_path, image_paths, process_func):
    """
    Extract features from cycling profile images using a trained encoder
    for use in an LSTM model.
    
    Args:
        encoder_path (str): Path to the saved encoder model
        image_paths (list): List of image file paths
        process_func (function): Function to preprocess images
        
    Returns:
        numpy.ndarray: Extracted features for each image
    """
    # Load the trained encoder
    encoder = load_model(encoder_path)
    print(f"Loaded encoder model from {encoder_path}")
    
    # Process images
    processed_images = []
    valid_paths = []
    
    for path in image_paths:
        try:
            processed = process_func(path)
            # Add channel dimension for keras
            processed = np.expand_dims(processed, axis=-1)
            processed_images.append(processed)
            valid_paths.append(path)
        except Exception as e:
            print(f"Error processing {path}: {e}")
    
    if not processed_images:
        raise ValueError("No images were successfully processed")
    
    # Convert to numpy array
    processed_images = np.array(processed_images)
    
    # Extract features using encoder
    features = encoder.predict(processed_images)
    
    print(f"Extracted features shape: {features.shape}")
    print(f"Features extracted from {len(valid_paths)} images")
    
    return features, valid_paths

def prepare_sequence_data(features, valid_paths, sequence_length=10, step=1):
    """
    Prepare sequence data for LSTM training by organizing features into sequences.
    This assumes the valid_paths are sorted in a meaningful order (e.g., by time,
    stage number, etc.)
    
    Args:
        features (numpy.ndarray): Extracted features from images
        valid_paths (list): List of valid image paths
        sequence_length (int): Length of sequences for LSTM
        step (int): Step size between sequences
        
    Returns:
        tuple: (X, feature_dim) where X is sequence data and feature_dim is feature dimension
    """
    feature_dim = features.shape[1]
    
    # Create sequences
    sequences = []
    
    for i in range(0, len(features) - sequence_length + 1, step):
        sequences.append(features[i:i + sequence_length])
    
    if not sequences:
        raise ValueError(f"Could not create any sequences with length {sequence_length} from {len(features)} features")
    
    X = np.array(sequences)
    print(f"Created {len(sequences)} sequences with shape {X.shape}")
    
    return X, feature_dim

def save_features(features, valid_paths, output_dir='features'):
    """
    Save extracted features and corresponding paths for later use.
    
    Args:
        features (numpy.ndarray): Extracted features
        valid_paths (list): List of corresponding valid paths
        output_dir (str): Directory to save features
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save features
    np.save(os.path.join(output_dir, 'features.npy'), features)
    
    # Save paths as text file
    with open(os.path.join(output_dir, 'valid_paths.txt'), 'w') as f:
        for path in valid_paths:
            f.write(f"{path}\n")
    
    print(f"Saved features and paths to {output_dir}")

# Example usage
if __name__ == "__main__":
    from improved_code import get_all_images, treat_images
    
    # Get all image paths (assumed to be in order)
    image_paths = get_all_images()
    
    # Extract features using the trained encoder
    encoder_path = "results/encoder_model.h5"
    features, valid_paths = extract_features_for_lstm(encoder_path, image_paths, treat_images)
    
    # Save features for later use
    save_features(features, valid_paths)
    
    # Prepare sequence data for LSTM
    sequence_length = 10  # Adjust based on your specific needs
    X, feature_dim = prepare_sequence_data(features, valid_paths, sequence_length)
    
    print(f"Data ready for LSTM training with input shape: {X.shape}")
    print(f"Each feature vector has dimension: {feature_dim}")