import os
# Disable MPS (Apple GPU) BEFORE importing TensorFlow to avoid Metal shader errors
os.environ['TF_DISABLE_MPS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
# Actually hide GPU from TensorFlow
tf.config.set_visible_devices([], 'GPU')
import numpy as np
from cycling_manager.params import MASK_VALUE
from sklearn.metrics import precision_recall_curve, f1_score
from tensorflow.keras.metrics import Precision, Recall


class MaskedPrecision(Precision):
    """Custom Precision metric that handles masked values"""
    
    def __init__(self, mask_value=MASK_VALUE, thresholds=0.5, name='precision', **kwargs):
        super().__init__(thresholds=thresholds, name=name, **kwargs)
        self.mask_value = mask_value
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Create mask for non-masked values
        mask = tf.not_equal(y_true, self.mask_value)
        
        # Filter the predictions and true values using the mask
        y_true_filtered = tf.boolean_mask(y_true, mask)
        y_pred_filtered = tf.boolean_mask(y_pred, mask)
        
        # Make sure we properly distinguish between positive and negative examples
        y_true_filtered = tf.cast(tf.equal(y_true_filtered, 1), tf.float32)
        
        return super().update_state(y_true_filtered, y_pred_filtered, sample_weight)
    
    def get_config(self):
        config = super().get_config()
        config.update({"mask_value": self.mask_value})
        return config


class MaskedRecall(Recall):
    """Custom Recall metric that handles masked values"""
    
    def __init__(self, mask_value=MASK_VALUE, thresholds=0.5, name='recall', **kwargs):
        super().__init__(thresholds=thresholds, name=name, **kwargs)
        self.mask_value = mask_value
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Create mask for non-masked values
        mask = tf.not_equal(y_true, self.mask_value)
        
        # Filter the predictions and true values using the mask
        y_true_filtered = tf.boolean_mask(y_true, mask)
        y_pred_filtered = tf.boolean_mask(y_pred, mask)
        
        # Make sure we properly distinguish between positive and negative examples
        y_true_filtered = tf.cast(tf.equal(y_true_filtered, 1), tf.float32)
        
        return super().update_state(y_true_filtered, y_pred_filtered, sample_weight)
    
    def get_config(self):
        config = super().get_config()
        config.update({"mask_value": self.mask_value})
        return config


class FindBestThreshold(tf.keras.callbacks.Callback):
    """Callback to find the best threshold based on F1 score during training"""
    
    def __init__(self, validation_data, patience=3):
        super().__init__()
        # Handle both tuple format and generator format
        if hasattr(validation_data, '__len__') and not isinstance(validation_data, tf.keras.utils.Sequence):
            # Tuple format: (X_list, y)
            self.X_val = validation_data[0]  # List of input arrays
            self.y_val = validation_data[1]  # Target array
            self.is_generator = False
        else:
            # Generator format: store the generator
            self.val_generator = validation_data
            self.is_generator = True
            self.X_val = None
            self.y_val = None
        
        self.best_f1 = 0
        self.best_threshold = 0.5
        self.patience = patience
        self.wait = 0
        
    def on_epoch_end(self, epoch, logs=None):
        # Get data for threshold finding
        if self.is_generator:
            # Get first batch from generator for threshold calculation
            X_val_batch, y_val_batch = self.val_generator[0]
            y_pred = self.model.predict(X_val_batch, verbose=0)
            y_val_np = y_val_batch.numpy() if hasattr(y_val_batch, 'numpy') else y_val_batch
        else:
            # Use full validation data
            y_pred = self.model.predict(self.X_val, verbose=0)
            y_val_np = self.y_val.numpy() if isinstance(self.y_val, tf.Tensor) else self.y_val
            
        if isinstance(y_pred, tf.Tensor):
            y_pred_np = y_pred.numpy()
        else:
            y_pred_np = y_pred
        
        # Flatten and filter masked values
        y_val_flat = y_val_np.flatten().astype(np.float64)
        y_pred_flat = y_pred_np.flatten().astype(np.float64)

        # Filter out masked values (use tolerance for float comparison)
        mask = np.abs(y_val_flat - MASK_VALUE) > 1.0
        y_val_filtered = y_val_flat[mask]
        y_pred_filtered = y_pred_flat[mask]

        # Force binary: keep only 0 and 1 values
        binary_mask = np.isin(y_val_filtered, [0.0, 1.0])
        y_val_filtered = y_val_filtered[binary_mask]
        y_pred_filtered = y_pred_filtered[binary_mask]

        if len(y_val_filtered) == 0 or len(np.unique(y_val_filtered)) < 2:
            return  # Skip if no valid data or only one class

        # Calculate precision-recall curve
        precisions, recalls, thresholds = precision_recall_curve(y_val_filtered, y_pred_filtered)
        
        # Calculate F1 scores
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        
        if len(f1_scores) > 0:  # Ensure we have valid F1 scores
            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = thresholds[optimal_idx]
            max_f1 = f1_scores[optimal_idx]
            
            print(f"\nEpoch {epoch+1}: Best threshold = {optimal_threshold:.4f}, F1 = {max_f1:.4f}")
            
            if max_f1 > self.best_f1:
                self.best_f1 = max_f1
                self.best_threshold = optimal_threshold
                self.wait = 0
                print(f"New best threshold: {self.best_threshold:.4f} with F1: {self.best_f1:.4f}")
            else:
                self.wait += 1


class MaskAwareNormalization(tf.keras.layers.Layer):
    """Custom normalization layer that ignores masked values"""
    
    def __init__(self, mask_value=MASK_VALUE, **kwargs):
        super(MaskAwareNormalization, self).__init__(**kwargs)
        self.supports_masking = True
        self.mask_value = mask_value
        self.mean = None
        self.variance = None
        self._is_adapted = False
        
    def adapt(self, data):
        """Compute per-feature mean and variance, ignoring masked values.

        Data shape: (batch, timesteps, features).
        Output: mean and variance of shape (features,).
        """
        # Reshape to (N, features) — collapse batch and timesteps
        n_features = data.shape[-1]
        data_2d = tf.reshape(data, [-1, n_features])

        # Per-feature mask: (N, features)
        mask = tf.not_equal(data_2d, self.mask_value)
        mask_float = tf.cast(mask, tf.float32)
        data_float = tf.cast(data_2d, tf.float32)

        # Replace masked values with 0 for safe mean/variance computation
        safe_data = tf.where(mask, data_float, tf.zeros_like(data_float))

        # Per-feature count of valid values
        count = tf.reduce_sum(mask_float, axis=0) + 1e-10  # (features,)

        # Per-feature mean
        feat_mean = tf.reduce_sum(safe_data, axis=0) / count  # (features,)

        # Per-feature variance
        diff = tf.where(mask, (data_float - feat_mean), tf.zeros_like(data_float))
        feat_var = tf.reduce_sum(diff ** 2, axis=0) / count  # (features,)

        self.mean = tf.Variable(feat_mean, trainable=False, name='mean')
        self.variance = tf.Variable(feat_var, trainable=False, name='variance')
        self._is_adapted = True
    
    def compute_output_shape(self, input_shape):
        """Required for TimeDistributed compatibility"""
        return input_shape
    
    def build(self, input_shape):
        """Build the layer - required for proper initialization"""
        super(MaskAwareNormalization, self).build(input_shape)
        
    def call(self, inputs, mask=None):
        if not self._is_adapted or self.mean is None or self.variance is None:
            # If not adapted, just return inputs unchanged
            return inputs
        
        # Ensure inputs are float32
        inputs = tf.cast(inputs, tf.float32)
        
        # Create a mask for the inputs
        value_mask = tf.not_equal(inputs, self.mask_value)
        
        # Cast mean and variance to float32 to match inputs
        mean = tf.cast(self.mean, tf.float32)
        variance = tf.cast(self.variance, tf.float32)
        
        # Only normalize unmasked values
        normalized = tf.where(
            value_mask,
            (inputs - mean) / tf.sqrt(variance + 1e-10),
            inputs  # Keep masked values unchanged
        )
        
        return normalized
        
    def compute_mask(self, inputs, mask=None):
        # Either use provided mask or create from mask_value
        if mask is None:
            return tf.not_equal(inputs, self.mask_value)
        return mask
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "mask_value": self.mask_value,
            "_is_adapted": self._is_adapted
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)


def focal_loss(gamma=2.0, alpha=0.25):
    """
    Focal loss that handles masked values (MASK_VALUE)
    Ensures type compatibility between tensors
    """
    def loss_fn(y_true, y_pred):
        # Cast inputs to float32 to ensure type consistency
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        gamma_t = tf.cast(gamma, tf.float32)
        alpha_t = tf.cast(alpha, tf.float32)
        
        # Create mask for valid values (not masked)
        mask = tf.not_equal(y_true, MASK_VALUE)
        
        # Handle the case where all values might be masked
        if tf.reduce_sum(tf.cast(mask, tf.float32)) > 0:
            # Apply mask to both true values and predictions
            y_true_masked = tf.boolean_mask(y_true, mask)
            y_pred_masked = tf.boolean_mask(y_pred, mask)
            
            # Standard focal loss calculation on masked values
            # Ensure all operations use the same tensor type (float32)
            pt = tf.where(tf.equal(y_true_masked, 1.0), 
                         y_pred_masked, 
                         1.0 - y_pred_masked)
            
            # Create alpha tensor with same type
            alpha_factor = tf.where(tf.equal(y_true_masked, 1.0),
                                  alpha_t * tf.ones_like(y_true_masked, dtype=tf.float32),
                                  (1.0 - alpha_t) * tf.ones_like(y_true_masked, dtype=tf.float32))
            
            # Calculate focal weight
            focal_weight = tf.pow(1.0 - pt, gamma_t)
            
            # Calculate loss
            focal_loss = -alpha_factor * focal_weight * tf.math.log(pt + 1e-10)
            
            return tf.reduce_mean(focal_loss)
        else:
            # Return zero loss if all values are masked
            return tf.constant(0.0, dtype=tf.float32)
    
    # Set the name explicitly for saving/loading
    loss_fn.__name__ = f'focal_loss_gamma_{gamma}_alpha_{alpha}'
    
    return loss_fn


def calculate_alpha(y_data):
    """
    Calculate alpha based on class distribution, ignoring masked values
    
    Args:
        y_data: Target data array that may contain masked values (MASK_VALUE)
        
    Returns:
        float: Alpha value for focal loss
    """
    # Filter out masked values
    valid_data = y_data[y_data != MASK_VALUE]
    
    # Count positive and negative examples
    positive_count = np.sum(valid_data == 1)
    negative_count = np.sum(valid_data == 0)
    
    # Calculate alpha (proportion of positive examples)
    alpha = positive_count / (positive_count + negative_count)
    
    print(f"Class distribution - Positives: {positive_count}, Negatives: {negative_count}")
    print(f"Alpha value: {alpha:.4f}")
    
    return alpha


def masked_binary_crossentropy(y_true, y_pred):
    """
    Binary crossentropy loss that ignores masked values (MASK_VALUE).

    Cast y_true to float32 first (may be int32 from pad_sequences),
    then replace MASK_VALUE with 0 BEFORE computing BCE.
    """
    # Cast to float32 — y_true may be int32 from pad_sequences
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Mask: True for valid values, False for MASK_VALUE
    mask = tf.cast(tf.abs(y_true - MASK_VALUE) > 1.0, tf.float32)

    # Replace masked values with 0 to prevent BCE overflow
    y_true_safe = y_true * mask  # masked positions become 0

    # Clip predictions to prevent log(0)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

    # Compute BCE manually
    bce = -(y_true_safe * tf.math.log(y_pred) + (1 - y_true_safe) * tf.math.log(1 - y_pred))

    # Zero out masked positions and average over valid ones only
    masked_bce = bce * mask
    return tf.reduce_sum(masked_bce) / (tf.reduce_sum(mask) + 1e-7)


# Custom objects dictionary for model saving/loading
CUSTOM_OBJECTS = {
    'MaskedRecall': MaskedRecall,
    'MaskedPrecision': MaskedPrecision,
    'MaskAwareNormalization': MaskAwareNormalization,
    'focal_loss': focal_loss,
    'masked_binary_crossentropy': masked_binary_crossentropy,
    'FindBestThreshold': FindBestThreshold,
    'calculate_alpha': calculate_alpha
}

def get_custom_objects():
    return CUSTOM_OBJECTS