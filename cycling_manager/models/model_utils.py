from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization, Lambda, TimeDistributed, Dense, BatchNormalization
from tensorflow import Tensor

import tensorflow as tf
from tensorflow.keras import backend as K

from tensorflow.keras.initializers import Constant
from colorama import Fore, Style
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np

from tensorflow.keras.metrics import TopKCategoricalAccuracy, Precision, AUC, RootMeanSquaredError, Recall

class MaskedPrecision(Precision):
    def __init__(self, mask_value=-1000., thresholds=0.5, name='precision', **kwargs):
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
    def __init__(self, mask_value=-1000., thresholds=0.5, name='recall', **kwargs):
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
    def __init__(self, validation_data, patience=3):
        super().__init__()
        self.X_val, self.y_val = validation_data
        self.best_f1 = 0
        self.best_threshold = 0.5
        self.patience = patience
        self.wait = 0
        
    def on_epoch_end(self, epoch, logs=None):
        y_pred = self.model.predict(self.X_val)
        precisions, recalls, thresholds = precision_recall_curve(self.y_val, y_pred)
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
    def __init__(self, mask_value=-1000., **kwargs):
        super(MaskAwareNormalization, self).__init__(**kwargs)
        self.supports_masking = True
        self.mask_value = mask_value
        self.mean = None
        self.variance = None
        
    def adapt(self, data):
        # Create a mask for values that should be considered
        mask = tf.not_equal(data, self.mask_value)
        # Get only the valid values
        valid_data = tf.boolean_mask(data, mask)
        # Calculate statistics on valid data only
        self.mean = tf.reduce_mean(valid_data, axis=0)
        self.variance = tf.math.reduce_variance(valid_data, axis=0)
        
    def call(self, inputs, mask=-1000.):
        # Create a mask for the inputs
        value_mask = tf.not_equal(inputs, self.mask_value)
        
        # Only normalize unmasked values
        normalized = inputs
        
        # Where mask is True, apply normalization
        normalized = tf.where(
            value_mask,
            (inputs - self.mean) / tf.sqrt(self.variance + 1e-10),
            inputs  # Keep masked values unchanged
        )
        
        return normalized
        
    def compute_mask(self, inputs, mask=None):
        # Either use provided mask or create from mask_value
        if mask is None:
            return tf.not_equal(inputs, self.mask_value)
        return mask

def attention_time_distributed(target:Tensor, source:Tensor, num_heads:int, key_dim:int, attention_axes:tuple, return_attention_score:bool = False):
    
    """
    Takes in target and source tensors
    --> returns time distributed output layer
    """
    
    layer = MultiHeadAttention(
        num_heads=num_heads, key_dim = key_dim ,attention_axes=attention_axes)
    
    if return_attention_score:
        layer_output, weights = layer(target, source,return_attention_scores=return_attention_score)
        
    else:
        layer_output = layer(target, source,return_attention_scores=return_attention_score)
    
    output_tensor = TimeDistributed(Lambda(lambda x: x))(layer_output)
    
    if return_attention_score:
        return output_tensor, weights

    return output_tensor


def attention_ff(tensor:Tensor, neurons:int, name:str, activation:str = 'relu'):
    
    """
    Feed forward block
    - contains Dense + LayerNormalization
    """
    
    ff = TimeDistributed(Dense(neurons, activation=activation, name=name))(tensor)
    norm = TimeDistributed(LayerNormalization())(ff)
    return norm

class CustomReduce(tf.keras.layers.Layer):
    
    """Identifies masking values for conv1dlstm"""

    def __init__(self):
        super(CustomReduce, self).__init__()

    def call(self, inputs):
        return tf.reduce_all(tf.reduce_any(tf.not_equal(inputs, -999), axis=-1, keepdims=False), axis=2)

class CustomDenseReluLayer(tf.keras.layers.Layer):
    def __init__(self, units=32, activation = 'relu', kernel_initializer='glorot_uniform', bias_initializer='zeros'):
        super(CustomDenseReluLayer, self).__init__()
        self.units = units
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.activation = tf.keras.activations.get(activation)
    
    def build(self, input_shape):
        self.kernel = self.add_weight("kernel", shape=(input_shape[-1], self.units), initializer=self.kernel_initializer, trainable=True)
        self.bias = self.add_weight("bias", shape=(self.units,), initializer=self.bias_initializer, trainable=True)
    
    def call(self, inputs, mask=None):
        output = tf.matmul(inputs, self.kernel) + self.bias
        if mask is not None:
            mask = tf.cast(mask, dtype=tf.float32)
            mask = tf.expand_dims(mask, axis=-1)  # Add a dimension for broadcasting
            output *= mask
        return self.activation(output)
    
    def compute_mask(self, inputs, mask=None):
        return mask
    
    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'units': self.units,
            'kernel_initializer': self.kernel_initializer,
            'bias_initializer': self.bias_initializer,
            'activation': self.activation,
        })
        return config


class MaskedBatchNormalization(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(MaskedBatchNormalization, self).__init__(**kwargs)

    def build(self, input_shape):
        self.epsilon = 1e-3  # small constant to prevent division by zero
        self.gamma = self.add_weight(name='gamma', shape=(input_shape[-1],), initializer='ones', trainable=True)
        self.beta = self.add_weight(name='beta', shape=(input_shape[-1],), initializer='zeros', trainable=True)

    def call(self, inputs, mask=None, training=None):
        masked_inputs = inputs if mask is None else inputs * tf.expand_dims(mask, -1)
        
        mean, variance = tf.nn.moments(masked_inputs, axes=[0, 1], keepdims=False)
        normalized_inputs = (masked_inputs - mean) / tf.sqrt(variance + self.epsilon)
        output = self.gamma * normalized_inputs + self.beta
        
        return output

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super(MaskedBatchNormalization, self).get_config()
        return config


class CustomSparseCategoricalAccuracy(tf.keras.metrics.Metric):
    def __init__(self, class_index, name='custom_sparse_categorical_accuracy', **kwargs):
        super(CustomSparseCategoricalAccuracy, self).__init__(name=name, **kwargs)
        self.class_index = class_index
        self.accuracy = tf.keras.metrics.SparseCategoricalAccuracy()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Filter predictions and labels for the desired class
        class_predictions = tf.gather(y_pred, tf.where(tf.equal(y_true, self.class_index)))
        #import ipdb;ipdb.set_trace()
        class_labels = tf.gather(y_true, tf.where(tf.equal(y_true, self.class_index)))
        # Update accuracy with filtered predictions and labels
        self.accuracy.update_state(class_labels, class_predictions)

    def result(self):
        return self.accuracy.result()

    def reset_state(self):
        self.accuracy.reset_states()


    
def custom_recall(y_true, y_pred):
    
    import ipdb;ipdb.set_trace()
    
    m1 = tf.keras.metrics.Recall()
    m2 = tf.keras.metrics.Recall()          
    
    y_true = tf.cast(y_true, dtype=tf.int32)
    actual_onehot = tf.one_hot(y_true, 3)
    actual_a = actual_onehot[1]
    pred_a = tf.reshape(y_pred[1], (1,3))
    actual_b = actual_onehot[2]
    pred_b = tf.reshape(y_pred[2], (1,3))  
    m1.update_state(actual_a, pred_a)
    m2.update_state(actual_b, pred_b)   
    return (m1.result() + m2.result())/2

def get_bias(y_decoder):
    
    """
    extracts bias for imbalanced y -> gets included in model
    """

    unique_values = np.unique(y_decoder, return_counts=True)[-1]
    
    bias = np.array([np.log(unique_values[-1]/unique_values[0])])
    
    print(Fore.RED + f"\n bias {bias} for training set" + Style.RESET_ALL)
    
    bias = Constant(bias)
    
    return bias

def generate_class_weights(class_series, multi_class=True, one_hot_encoded=False):
  """
  Method to generate class weights given a set of multi-class or multi-label labels, both one-hot-encoded or not.
  Some examples of different formats of class_series and their outputs are:
    - generate_class_weights(['mango', 'lemon', 'banana', 'mango'], multi_class=True, one_hot_encoded=False)
    {'banana': 1.3333333333333333, 'lemon': 1.3333333333333333, 'mango': 0.6666666666666666}
    - generate_class_weights([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], multi_class=True, one_hot_encoded=True)
    {0: 0.6666666666666666, 1: 1.3333333333333333, 2: 1.3333333333333333}
    - generate_class_weights([['mango', 'lemon'], ['mango'], ['lemon', 'banana'], ['lemon']], multi_class=False, one_hot_encoded=False)
    {'banana': 1.3333333333333333, 'lemon': 0.4444444444444444, 'mango': 0.6666666666666666}
    - generate_class_weights([[0, 1, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0]], multi_class=False, one_hot_encoded=True)
    {0: 1.3333333333333333, 1: 0.4444444444444444, 2: 0.6666666666666666}
  The output is a dictionary in the format { class_label: class_weight }. In case the input is one hot encoded, the class_label would be index
  of appareance of the label when the dataset was processed. 
  In multi_class this is np.unique(class_series) and in multi-label np.unique(np.concatenate(class_series)).
  Author: Angel Igareta (angel@igareta.com)
  """
  if multi_class:
    # If class is one hot encoded, transform to categorical labels to use compute_class_weight   
    if one_hot_encoded:
      class_series = np.argmax(class_series, axis=1)
  
    # Compute class weights with sklearn method
    class_labels = np.unique(class_series)
    class_weights = compute_class_weight(class_weight='balanced', classes=class_labels, y=class_series)
    return dict(zip(class_labels, class_weights))
  else:
    # It is neccessary that the multi-label values are one-hot encoded
    mlb = None
    if not one_hot_encoded:
      mlb = MultiLabelBinarizer()
      class_series = mlb.fit_transform(class_series)

    n_samples = len(class_series)
    n_classes = len(class_series[0])

    # Count each class frequency
    class_count = [0] * n_classes
    for classes in class_series:
        for index in range(n_classes):
            if classes[index] != 0:
                class_count[index] += 1
    
    # Compute class weights using balanced method
    class_weights = [n_samples / (n_classes * freq) if freq > 0 else 1 for freq in class_count]
    class_labels = range(len(class_weights)) if mlb is None else mlb.classes_
    return dict(zip(class_labels, class_weights))

class DynamicThresholdMetric(tf.keras.metrics.Metric):
    def __init__(self, threshold_finder, metric_type='precision', name=None, **kwargs):
        if name is None:
            name = f'dynamic_{metric_type}'
        super().__init__(name=name, **kwargs)
        self.threshold_finder = threshold_finder
        self.metric_type = metric_type
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')
        
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Get current best threshold
        if hasattr(self.threshold_finder, 'best_threshold'):
            threshold = self.threshold_finder.best_threshold
        else:
            threshold = 0.5
            
        # Create mask for valid values
        mask = tf.not_equal(y_true, -1000.)
        
        # Apply threshold
        y_pred_thresh = tf.cast(y_pred >= threshold, tf.float32)
        
        # Filter valid values
        y_true_valid = tf.boolean_mask(y_true, mask)
        y_pred_valid = tf.boolean_mask(y_pred_thresh, mask)
        
        if self.metric_type == 'precision':
            tp = tf.reduce_sum(y_true_valid * y_pred_valid)
            fp = tf.reduce_sum((1 - y_true_valid) * y_pred_valid)
            metric_value = tp / (tp + fp + 1e-7)
        elif self.metric_type == 'recall':
            tp = tf.reduce_sum(y_true_valid * y_pred_valid)
            fn = tf.reduce_sum(y_true_valid * (1 - y_pred_valid))
            metric_value = tp / (tp + fn + 1e-7)
        elif self.metric_type == 'f1':
            tp = tf.reduce_sum(y_true_valid * y_pred_valid)
            fp = tf.reduce_sum((1 - y_true_valid) * y_pred_valid)
            fn = tf.reduce_sum(y_true_valid * (1 - y_pred_valid))
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)
            metric_value = 2 * precision * recall / (precision + recall + 1e-7)
        
        self.total.assign_add(metric_value)
        self.count.assign_add(1)
    
    def result(self):
        return self.total / self.count
    
    def reset_state(self):
        self.total.assign(0)
        self.count.assign(0)
        
def calculate_class_weights(self, y):
    """Calculate class weights for imbalanced dataset"""
    # Get valid labels (not masked)
    mask = y != -1000.0
    valid_labels = y[mask]
    
    # Calculate class distribution
    n_samples = len(valid_labels)
    n_positive = np.sum(valid_labels == 1)
    n_negative = np.sum(valid_labels == 0)
    
    # Calculate weights (inverse of class frequency)
    weight_positive = n_samples / (2 * n_positive)
    weight_negative = n_samples / (2 * n_negative)
    
    class_weights = {0: weight_negative, 1: weight_positive}
    
    print(f"Class distribution - Negative: {n_negative}, Positive: {n_positive}")
    print(f"Class weights - Negative: {weight_negative:.4f}, Positive: {weight_positive:.4f}")
    
    return class_weights