import os
import cv2
import numpy as np

import tensorflow as tf

# Method 1: Set environment variable to disable GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DISABLE_MPS"] = "1"  # Specifically for Mac Metal

# Method 2: Explicitly disable all GPU devices through TensorFlow API
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.set_visible_devices([], 'GPU')

print("GPU devices available:", tf.config.list_physical_devices('GPU'))
print("Running on CPU only mode")

from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, Conv2DTranspose, Reshape
from tensorflow.keras.layers import Activation, BatchNormalization, LeakyReLU, Dropout, MaxPool2D, UpSampling2D
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
import mlflow
import time
from dotenv import load_dotenv


# Load environment variables for MLflow
load_dotenv()
MLFLOW_EXPERIMENT = os.getenv('MLFLOW_EXPERIMENT', 'cycling-profiles-autoencoder')
ARTIFACT_ROOT = os.getenv('ARTIFACT_ROOT', 'mlflow-artifacts')
MLFLOW_MODEL = os.getenv('MLFLOW_MODEL', 'cycling_profile_autoencoder')


def save_model(model=None,
               params=None,
               metrics=None,
               artifact=None,
               artifacts=None) -> None:
    """
    Persist trained model, params and metrics to MLflow
    
    Args:
        model: The trained model to save
        params: Dictionary of parameters to log
        metrics: Dictionary of metrics to log
        artifact: Single artifact path to log
        artifacts: Directory of artifacts to log
    """
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    if os.environ.get("MODEL_TARGET") == "mlflow":
        try:
            mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=ARTIFACT_ROOT)
            print(f'Created new experiment: {MLFLOW_EXPERIMENT}')
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
        except:
            print(f'Experiment {MLFLOW_EXPERIMENT} already exists')
            mlflow.set_experiment(MLFLOW_EXPERIMENT)

        # Log the model parameters to MLflow
        mlflow.end_run()
        with mlflow.start_run() as run:
            print(f"Active run_id: {run.info.run_id}")
            
            mlflow.tensorflow.autolog()
            
            if params is not None:
                mlflow.log_params(params)

            if metrics is not None:
                mlflow.log_metrics(metrics)
            
            if artifact is not None:
                mlflow.log_artifact(artifact)
                
            if artifacts is not None:
                mlflow.log_artifacts(artifacts, artifact_path="preds")

            if model is not None:
                mlflow.tensorflow.log_model(
                    model=model,
                    artifact_path="model",
                    registered_model_name=MLFLOW_MODEL,
                )
            
            print(f"Model and artifacts logged to MLflow (Run ID: {run.info.run_id})")
    else:
        print("MODEL_TARGET not set to 'mlflow', skipping MLflow logging")



def get_all_images(base_path='raw_data', image_dir='profiles', year_filter='2019'):
    """
    Get all image paths from the specified directory that contain the year_filter in the filename.
    
    Args:
        base_path (str): Base path to the data directory
        image_dir (str): Subdirectory name under 'img' containing the images
        year_filter (str): String to filter filenames (e.g., '2019')
        
    Returns:
        list: List of paths to images with year_filter in the filename
    """
    # Define the full path to the image directory
    images_path = os.path.join(base_path, 'img', image_dir)
    
    # Initialize list for image paths
    filtered_images = []
    
    # Check if the directory exists
    if not os.path.exists(images_path):
        print(f"Warning: Directory {images_path} does not exist")
        return filtered_images
    
    # Get all files in the profiles directory
    try:
        files = os.listdir(images_path)
        
        # Filter for image files containing year_filter in the filename
        for filename in files:
            if year_filter in filename and (filename.lower().endswith('.jpg') or 
                                      filename.lower().endswith('.jpeg') or 
                                      filename.lower().endswith('.png')):
                full_path = os.path.join(images_path, filename)
                filtered_images.append(full_path)
                
        print(f"Found {len(filtered_images)} images with '{year_filter}' in the filename in '{image_dir}' directory")
        
        # If no images found, print a warning
        if len(filtered_images) == 0:
            print(f"Warning: No images with '{year_filter}' in the filename were found in '{image_dir}' directory")
        
    except Exception as e:
        print(f"Error accessing directory {images_path}: {e}")
    
    return filtered_images


def treat_images(path, target_size=(128, 128), green_hsv_range=((40, 20, 50), (90, 255, 255))):
    """
    Preprocess images to isolate the green parts of the elevation profile.
    Convert to float32 for Metal compatibility.
    
    Args:
        path (str): Path to the image file
        target_size (tuple): Size to resize the image to (dynamic)
        green_hsv_range (tuple): HSV range for green color detection ((h_min, s_min, v_min), (h_max, s_max, v_max))
        
    Returns:
        numpy.ndarray: Processed image normalized to [0, 1] as float32
    """
    # Load and resize image
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    
    img = cv2.resize(img, target_size)
    
    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Create mask for green parts of the elevation profile
    # Using the provided HSV range parameters
    lower_green, upper_green = green_hsv_range
    mask_green = cv2.inRange(hsv, lower_green, upper_green)  # Green mask
    
    # Use only the green mask
    mask = mask_green
    
    # Apply mask to original image
    imask = mask > 0
    extracted = np.zeros_like(img, np.uint8)
    extracted[imask] = img[imask]
    
    # Convert to grayscale
    gray = cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to create binary image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    
    # Convert to float32 for Metal compatibility - important!
    # This avoids the MPS error with boolean values
    return (binary / 255.0).astype(np.float32)


def build_autoencoder(input_shape=(128, 128, 1), latent_dim=100):
    """
    Build and return a convolutional autoencoder.
    
    Args:
        input_shape (tuple): Shape of input images (height, width, channels)
        latent_dim (int): Dimension of the latent space
        
    Returns:
        tuple: (encoder, decoder, autoencoder) models
    """
    # === ENCODER ===
    input_img = Input(shape=input_shape, name='encoder_input')
    
    # Encoding layers
    x = Conv2D(32, (3, 3), strides=2, padding='same', name='encoder_conv_1')(input_img)
    x = LeakyReLU(alpha=0.2, name='encoder_leaky_1')(x)
    x = BatchNormalization(name='encoder_bn_1')(x)
    
    x = Conv2D(64, (3, 3), strides=2, padding='same', name='encoder_conv_2')(x)
    x = LeakyReLU(alpha=0.2, name='encoder_leaky_2')(x)
    x = BatchNormalization(name='encoder_bn_2')(x)
    
    x = Conv2D(128, (3, 3), strides=2, padding='same', name='encoder_conv_3')(x)
    x = LeakyReLU(alpha=0.2, name='encoder_leaky_3')(x)
    x = BatchNormalization(name='encoder_bn_3')(x)
    
    # Before flattening, remember the shape
    conv_shape = K.int_shape(x)
    
    # Flatten and encode to latent space
    x = Flatten(name='encoder_flatten')(x)
    latent = Dense(latent_dim, name='encoder_dense')(x)
    
    # Build the encoder model
    encoder = Model(input_img, latent, name='encoder')
    
    # === DECODER ===
    decoder_input = Input(shape=(latent_dim,), name='decoder_input')
    
    # Decode from latent space to original dimensions
    x = Dense(conv_shape[1] * conv_shape[2] * conv_shape[3], name='decoder_dense')(decoder_input)
    x = Reshape((conv_shape[1], conv_shape[2], conv_shape[3]), name='decoder_reshape')(x)
    
    x = Conv2DTranspose(128, (3, 3), strides=2, padding='same', name='decoder_convt_1')(x)
    x = LeakyReLU(alpha=0.2, name='decoder_leaky_1')(x)
    x = BatchNormalization(name='decoder_bn_1')(x)
    
    x = Conv2DTranspose(64, (3, 3), strides=2, padding='same', name='decoder_convt_2')(x)
    x = LeakyReLU(alpha=0.2, name='decoder_leaky_2')(x)
    x = BatchNormalization(name='decoder_bn_2')(x)
    
    x = Conv2DTranspose(32, (3, 3), strides=2, padding='same', name='decoder_convt_3')(x)
    x = LeakyReLU(alpha=0.2, name='decoder_leaky_3')(x)
    x = BatchNormalization(name='decoder_bn_3')(x)
    
    # Output layer
    x = Conv2DTranspose(input_shape[2], (3, 3), padding='same', name='decoder_convt_4')(x)
    decoder_output = Activation('sigmoid', name='decoder_output')(x)
    
    # Build the decoder model
    decoder = Model(decoder_input, decoder_output, name='decoder')
    
    # === AUTOENCODER ===
    # Connect encoder and decoder
    autoencoder_input = input_img
    autoencoder_output = decoder(encoder(autoencoder_input))
    autoencoder = Model(autoencoder_input, autoencoder_output, name='autoencoder')
    
    return encoder, decoder, autoencoder


def process_dataset(image_paths, target_size=(128, 128)):
    """
    Process all images and prepare dataset for autoencoder.
    
    Args:
        image_paths (list): List of image file paths
        target_size (tuple): Size to resize images to
        
    Returns:
        numpy.ndarray: Processed images ready for autoencoder training
    """
    processed_images = []
    
    for path in image_paths:
        try:
            # Use the specified target size
            processed = treat_images(path, target_size=target_size)
            # Add channel dimension for keras
            processed = np.expand_dims(processed, axis=-1)
            processed_images.append(processed)
        except Exception as e:
            print(f"Error processing {path}: {e}")
    
    # Check if we have any processed images
    if len(processed_images) == 0:
        print("Warning: No images were successfully processed")
        return np.array([])
    
    return np.array(processed_images)


def compile_and_train(autoencoder, x_train, epochs=50, batch_size=32, checkpoint_path='model_checkpoints'):
    """
    Compile and train the autoencoder with callbacks for monitoring and optimization.
    
    Args:
        autoencoder: Keras autoencoder model
        x_train: Training data
        epochs: Number of epochs to train
        batch_size: Batch size for training
        checkpoint_path: Path to save model checkpoints
        
    Returns:
        History object
    """
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
    import os
    import datetime
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_path, exist_ok=True)
    
    # Define callbacks
    callbacks = [
        # Model checkpoint: Save the best model based on validation loss
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_path, 'autoencoder_best_cpu.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        ),
        
        # Early stopping: Stop training when validation loss doesn't improve
        EarlyStopping(
            monitor='val_loss',
            patience=10,  # Number of epochs with no improvement after which training will stop
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate: Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,   # Factor by which to reduce learning rate
            patience=5,   # Number of epochs with no improvement after which learning rate will be reduced
            min_lr=1e-6,  # Lower bound on the learning rate
            verbose=1
        ),
        
        # TensorBoard: Visualize training progress in TensorBoard
        TensorBoard(
            log_dir=os.path.join('logs', datetime.datetime.now().strftime("%Y%m%d-%H%M%S")),
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        )
    ]
    
    # Compile the model
    autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy')
    
    # Train with callbacks and validation split
    history = autoencoder.fit(
        x_train, x_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"Best validation loss: {min(history.history['val_loss'])}")
    return history


def setup_tensorflow_metal():
    """
    Configure TensorFlow to use Metal acceleration on macOS if available.
    
    Returns:
        bool: True if Metal acceleration is enabled, False otherwise
    """
    import platform
    
    use_metal = False
    if platform.system() == 'Darwin':  # macOS
        try:
            # Configure TensorFlow to use Metal
            physical_devices = tf.config.list_physical_devices('GPU')
            if len(physical_devices) > 0:
                tf.config.experimental.set_memory_growth(physical_devices[0], True)
                print("Metal GPU acceleration is available and enabled!")
                use_metal = True
        except Exception as e:
            print(f"Error setting up Metal acceleration: {e}")
            print("Falling back to CPU execution")
    
    if not use_metal:
        print("Running on CPU (Metal acceleration not available)")
    
    return use_metal


def find_2019_images_recursive(base_path='raw_data', year_filter='2019'):
    """
    Recursively search for all image files containing year_filter in their filename.
    
    Args:
        base_path (str): Base path to start the search
        year_filter (str): String to filter filenames (e.g., '2019')
        
    Returns:
        list: List of paths to images with year_filter in the filename
    """
    filtered_images = []
    
    # Check if the directory exists
    if not os.path.exists(base_path):
        print(f"Warning: Directory {base_path} does not exist")
        return filtered_images
    
    # Walk through all directories recursively
    for root, dirs, files in os.walk(base_path):
        # Filter image files with year_filter in the name
        for filename in files:
            if year_filter in filename and (filename.lower().endswith('.jpg') or 
                                      filename.lower().endswith('.jpeg') or 
                                      filename.lower().endswith('.png')):
                full_path = os.path.join(root, filename)
                filtered_images.append(full_path)
    
    print(f"Found {len(filtered_images)} images with '{year_filter}' in the filename")
    
    # If no images found, print a warning
    if len(filtered_images) == 0:
        print(f"Warning: No images with '{year_filter}' in the filename were found")
    
    return filtered_images


def visualize_preprocessing(image_path, target_size=(128, 128), green_hsv_range=((40, 20, 50), (90, 255, 255))):
    """
    Visualize each step of the preprocessing pipeline to extract elevation profiles.
    
    Args:
        image_path (str): Path to the cycling profile image
        target_size (tuple): Size to resize the image to
        green_hsv_range (tuple): HSV range for green color detection
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    
    # Load and resize image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    original = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for display
    img = cv2.resize(img, target_size)
    resized = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to HSV for better color segmentation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Focus only on green parts of the elevation profile
    # Use the provided HSV range for green
    lower_green, upper_green = green_hsv_range
    mask_green = cv2.inRange(hsv, lower_green, upper_green)  # Green mask
    
    # Use only the green mask
    combined_mask = mask_green
    
    # Apply mask to original image
    imask = combined_mask > 0
    extracted = np.zeros_like(img, np.uint8)
    extracted[imask] = img[imask]
    extracted_rgb = cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB)
    
    # Convert to grayscale
    gray = cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to create binary image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    
    # Create visualization
    plt.figure(figsize=(15, 10))
    gs = GridSpec(3, 3, figure=plt.gcf())
    
    # Original image
    ax1 = plt.subplot(gs[0, :])
    ax1.imshow(original)
    ax1.set_title('Original Image')
    ax1.axis('off')
    
    # Resized image
    ax2 = plt.subplot(gs[1, 0])
    ax2.imshow(resized)
    ax2.set_title('Resized Image')
    ax2.axis('off')
    
    # Green mask
    ax3 = plt.subplot(gs[1, 1])
    ax3.imshow(mask_green, cmap='gray')
    ax3.set_title('Green Mask')
    ax3.axis('off')
    
    # HSV Color Space
    ax4 = plt.subplot(gs[1, 2])
    ax4.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    ax4.set_title('HSV Color Space')
    ax4.axis('off')
    
    # Combined mask
    ax5 = plt.subplot(gs[2, 0])
    ax5.imshow(combined_mask, cmap='gray')
    ax5.set_title('Combined Mask')
    ax5.axis('off')
    
    # Extracted profile
    ax6 = plt.subplot(gs[2, 1])
    ax6.imshow(extracted_rgb)
    ax6.set_title('Extracted Profile')
    ax6.axis('off')
    
    # Binary image
    ax7 = plt.subplot(gs[2, 2])
    ax7.imshow(binary, cmap='gray')
    ax7.set_title('Binary Image (Final)')
    ax7.axis('off')
    
    plt.tight_layout()
    plt.savefig('preprocessing_visualization.png', dpi=300)
    plt.show()
    
    return (binary / 255.0).astype(np.float32)  # Return normalized image


# Example usage
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from tensorflow.keras.models import load_model
    import platform
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train a cycling profile autoencoder')
    parser.add_argument('--base_path', type=str, default='raw_data', help='Base path to the data directory')
    parser.add_argument('--image_dir', type=str, default='profiles', help='Subdirectory name under img containing the images')
    parser.add_argument('--year_filter', type=str, default='2019', help='String to filter filenames')
    parser.add_argument('--image_size', type=int, nargs=2, default=[128, 128], help='Image size as width height')
    parser.add_argument('--latent_dim', type=int, default=100, help='Dimension of the latent space')
    parser.add_argument('--results_dir', type=str, default='results_autoencoder/profiles', help='Directory to save results')
    parser.add_argument('--epochs', type=int, default=250, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--use_mlflow', action='store_true', default=True, help='Enable MLflow tracking')
    args = parser.parse_args()
    
    # Set MLflow environment if enabled
    if args.use_mlflow:
        os.environ["MODEL_TARGET"] = "mlflow"
    
    # Set up Metal acceleration if available
    #use_metal = setup_tensorflow_metal()
    use_metal=False
    
    # Get images with specified filter in the filename
    image_paths = get_all_images(
        base_path=args.base_path, 
        image_dir=args.image_dir, 
        year_filter=args.year_filter
    )
    
    # Print the found image paths for verification
    if len(image_paths) > 0:
        print("\nFound images:")
        for path in image_paths:
            print(f"  - {path}")
    
    # Process all images with the specified size
    image_size = tuple(args.image_size)
    x_train = process_dataset(image_paths, target_size=image_size)
    
    # Check if we have enough data to continue
    if len(x_train) == 0:
        print("No images to process. Exiting.")
        exit()
    
    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.results_dir, 'checkpoints')
    
    # Build autoencoder with specified image size and latent dimension
    input_shape = (image_size[0], image_size[1], 1)
    encoder, decoder, autoencoder = build_autoencoder(
        input_shape=input_shape, 
        latent_dim=args.latent_dim
    )
    
    # Print model summary
    print("Encoder Summary:")
    encoder.summary()
    print("\nDecoder Summary:")
    decoder.summary()
    print("\nAutoencoder Summary:")
    autoencoder.summary()
    
    # Train autoencoder with callbacks
    history = compile_and_train(
        autoencoder, 
        x_train, 
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_path=checkpoint_path
    )
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Learning rate plot if available
    if 'lr' in history.history:
        plt.subplot(1, 2, 2)
        plt.semilogy(history.history['lr'], label='Learning Rate')
        plt.title('Learning Rate over Time')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate (log scale)')
        plt.legend()
    
    plt.tight_layout()
    history_plot_path = os.path.join(args.results_dir, 'training_history.png')
    plt.savefig(history_plot_path)
    plt.close()
    
    # Save models
    encoder_path = os.path.join(args.results_dir, 'encoder_model_cpu.h5')
    decoder_path = os.path.join(args.results_dir, 'decoder_model_cpu.h5')
    autoencoder_path = os.path.join(args.results_dir, 'autoencoder_model_cpu.h5')
    
    encoder.save(encoder_path)
    decoder.save(decoder_path)
    autoencoder.save(autoencoder_path)
    
    # Try to load the best model from checkpoints if available
    best_model_path = os.path.join(checkpoint_path, 'autoencoder_best_cpu.h5')
    reconstruction_plot_path = ""
    
    if os.path.exists(best_model_path):
        best_autoencoder = load_model(best_model_path)
        print(f"Loaded best model from {best_model_path}")
        
        # Visualize some reconstructions from the best model
        n_samples = min(5, len(x_train))
        samples = x_train[:n_samples]
        reconstructions = best_autoencoder.predict(samples)
        
        plt.figure(figsize=(20, 4))
        for i in range(n_samples):
            # Original
            plt.subplot(2, n_samples, i+1)
            plt.imshow(samples[i].reshape(image_size), cmap='gray')
            plt.title(f"Original {i+1}")
            plt.axis('off')
            
            # Reconstruction
            plt.subplot(2, n_samples, i+n_samples+1)
            plt.imshow(reconstructions[i].reshape(image_size), cmap='gray')
            plt.title(f"Reconstructed {i+1}")
            plt.axis('off')
            
        plt.tight_layout()
        reconstruction_plot_path = os.path.join(args.results_dir, 'reconstructions.png')
        plt.savefig(reconstruction_plot_path)
        plt.close()
    
    # Prepare evaluation metrics
    eval_metrics = {
        'final_loss': history.history['loss'][-1],
        'final_val_loss': history.history['val_loss'][-1],
        'best_val_loss': min(history.history['val_loss']),
        'epochs_trained': len(history.history['loss']),
        'metal_acceleration': use_metal
    }
    
    # Prepare model parameters
    model_params = {
        'image_size_width': image_size[0],
        'image_size_height': image_size[1],
        'latent_dim': args.latent_dim,
        'batch_size': args.batch_size,
        'initial_learning_rate': 0.001,
        'year_filter': args.year_filter,
        'image_dir': args.image_dir,
        'num_train_images': len(x_train)
    }
    
    # Log to MLflow if enabled
    if args.use_mlflow:
        # Save all models in the same experiment
        # First, create common params and metrics
        common_params = model_params.copy()
        common_metrics = eval_metrics.copy()
        
        # Save the full autoencoder model
        save_model(
            model=autoencoder,
            params={**common_params, 'model_type': 'autoencoder'},
            metrics=common_metrics,
            artifacts=args.results_dir
        )
        
        # Save the encoder model in the same experiment
        save_model(
            model=encoder,
            params={**common_params, 'model_type': 'encoder'},
            metrics=common_metrics
        )
        
        # Save the decoder model in the same experiment
        save_model(
            model=decoder,
            params={**common_params, 'model_type': 'decoder'},
            metrics=common_metrics
        )
        
        print("All models (autoencoder, encoder, decoder) logged to MLflow.")
        print(f"Experiment: {MLFLOW_EXPERIMENT}")
        print(f"Model name: {MLFLOW_MODEL}")
    else:
        print("MLflow logging disabled. Use --use_mlflow to enable.")
        
    print(f"Training complete and models saved in the '{args.results_dir}' directory.")
    print(f"Check '{args.results_dir}/training_history.png' for training curves.")
    if os.path.exists(reconstruction_plot_path):
        print(f"Check '{args.results_dir}/reconstructions.png' for sample reconstructions.")