import numpy as np
import tensorflow as tf


class StratifiedBatchGenerator(tf.keras.utils.Sequence):
    """
    Generates stratified batches ensuring each batch has minimum positive examples.
    """
    
    def __init__(self, X_list, y, batch_size=32, min_positives_per_batch=1, shuffle=True):
        """
        Args:
            X_list: List of input arrays [decoder_num, encoder_num, profile_decoder, etc.]
            y: Target labels
            batch_size: Batch size
            min_positives_per_batch: Minimum number of positive examples per batch
            shuffle: Whether to shuffle at epoch end
        """
        self.X_list = X_list
        self.y = y
        self.batch_size = batch_size
        self.min_positives_per_batch = min_positives_per_batch
        self.shuffle = shuffle
        
        # Convert to numpy if TensorFlow tensor
        if hasattr(y, 'numpy'):
            y_np = y.numpy()
        else:
            y_np = np.array(y)
        
        # Find positive and negative indices (handle different y shapes)
        y_reshaped = y_np.reshape(y_np.shape[0], -1)
        y_first = y_reshaped[:, 0]
        
        self.positive_indices = np.where(y_first == 1)[0]
        self.negative_indices = np.where(y_first == 0)[0]
        
        print(f"🎯 Stratified batching initialized: {len(self.positive_indices)} positives, {len(self.negative_indices)} negatives")
        
        self.on_epoch_end()
    
    def __len__(self):
        """Number of batches per epoch"""
        return int(np.floor(len(self.y) / self.batch_size))
    
    def __getitem__(self, index):
        """Generate one batch"""
        # Get batch indices
        batch_indices = self._get_stratified_batch_indices()
        
        # Generate batch (use tf.gather for TensorFlow tensors)
        X_batch = []
        for X in self.X_list:
            if hasattr(X, 'numpy'):
                # TensorFlow tensor
                X_batch.append(tf.gather(X, batch_indices))
            else:
                # Numpy array
                X_batch.append(X[batch_indices])
        
        if hasattr(self.y, 'numpy'):
            y_batch = tf.gather(self.y, batch_indices)
        else:
            y_batch = self.y[batch_indices]
        
        return X_batch, y_batch
    
    def _get_stratified_batch_indices(self):
        """Get indices for a stratified batch"""
        # Ensure minimum positives per batch
        n_positives = max(self.min_positives_per_batch, 
                         int(self.batch_size * len(self.positive_indices) / len(self.y)))
        n_negatives = self.batch_size - n_positives
        
        # Sample indices
        if len(self.positive_indices) >= n_positives:
            pos_batch = np.random.choice(self.positive_indices, size=n_positives, replace=False)
        else:
            # If not enough positives, use all and sample with replacement
            pos_batch = np.random.choice(self.positive_indices, size=n_positives, replace=True)
        
        if len(self.negative_indices) >= n_negatives:
            neg_batch = np.random.choice(self.negative_indices, size=n_negatives, replace=False)
        else:
            neg_batch = np.random.choice(self.negative_indices, size=n_negatives, replace=True)
        
        # Combine and shuffle
        batch_indices = np.concatenate([pos_batch, neg_batch])
        np.random.shuffle(batch_indices)
        
        return batch_indices
    
    def on_epoch_end(self):
        """Shuffle indices at epoch end if needed"""
        if self.shuffle:
            np.random.shuffle(self.positive_indices)
            np.random.shuffle(self.negative_indices)
