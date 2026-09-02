"""
Modern Utilities for Transformer-based Cycling Model
====================================================

Contains utility functions for the modern architecture including:
- Metrics creation
- Callback setup  
- Model saving/loading
- Prediction analysis
"""

import os
import json
import numpy as np
import tensorflow as tf
from datetime import datetime
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc

# ============================================================================
# METRICS AND LOSS FUNCTIONS
# ============================================================================

def masked_focal_loss(alpha=0.25, gamma=2.0, mask_value=-1000.0):
    """
    Clean implementation of masked focal loss for class imbalance
    
    Args:
        alpha: Focal loss alpha parameter
        gamma: Focal loss gamma parameter  
        mask_value: Value used for masking
    
    Returns:
        Loss function
    """
    def loss_fn(y_true, y_pred):
        # Ensure float32
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Create mask
        mask = tf.cast(tf.not_equal(y_true, mask_value), tf.float32)
        
        # Clip predictions
        y_pred = tf.clip_by_value(y_pred, 1e-8, 1 - 1e-8)
        
        # Calculate focal loss
        ce = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        focal_weight = alpha_t * tf.pow(1 - p_t, gamma)
        
        focal_loss = focal_weight * ce
        
        # Apply mask and return mean
        masked_loss = focal_loss * mask
        return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-8)
    
    return loss_fn

def get_modern_metrics(thresholds: List[float] = [0.1, 0.2, 0.3, 0.4, 0.5]) -> List[tf.keras.metrics.Metric]:
    """
    Create comprehensive metrics for modern model training
    
    Args:
        thresholds: List of thresholds to evaluate
    
    Returns:
        List of metrics
    """
    metrics = [
        # Threshold-independent metrics (most important)
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.AUC(curve='PR', name='auc_pr'),
        
        # Multiple threshold metrics
        tf.keras.metrics.BinaryAccuracy(name='accuracy'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
    ]
    
    # Add metrics for different thresholds
    for threshold in thresholds:
        metrics.extend([
            tf.keras.metrics.BinaryAccuracy(threshold=threshold, name=f'acc_{threshold}'),
            tf.keras.metrics.Precision(thresholds=threshold, name=f'prec_{threshold}'),
            tf.keras.metrics.Recall(thresholds=threshold, name=f'rec_{threshold}')
        ])
    
    return metrics

# ============================================================================
# CALLBACK CREATION
# ============================================================================

def create_modern_callbacks(timestamp: str, monitor: str = 'val_auc', 
                           patience: int = 15, lr_patience: int = 7,
                           min_lr: float = 1e-6, tensorboard: bool = True) -> List[tf.keras.callbacks.Callback]:
    """
    Create modern callbacks for stable training
    
    Args:
        timestamp: Timestamp for saving
        monitor: Metric to monitor
        patience: Patience for early stopping
        lr_patience: Patience for learning rate reduction
        min_lr: Minimum learning rate
        tensorboard: Whether to use TensorBoard
    
    Returns:
        List of callbacks
    """
    callbacks = []
    
    # Early stopping
    callbacks.append(tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=True,
        verbose=1,
        mode='max' if 'auc' in monitor else 'auto'
    ))
    
    # Learning rate reduction
    callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
        monitor=monitor,
        factor=0.5,
        patience=lr_patience,
        min_lr=min_lr,
        verbose=1,
        mode='max' if 'auc' in monitor else 'auto'
    ))
    
    # Model checkpointing
    checkpoint_path = f'models/modern_model/{timestamp}/checkpoints'
    os.makedirs(checkpoint_path, exist_ok=True)
    
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(
        filepath=f'{checkpoint_path}/best_model',  # Remove .h5 extension
        monitor=monitor,
        save_best_only=True,
        save_format='tf',  # Use TensorFlow SavedModel format
        verbose=1,
        mode='max' if 'auc' in monitor else 'auto'
    ))
    
    # TensorBoard
    if tensorboard:
        log_dir = f'models/modern_model/{timestamp}/logs'
        os.makedirs(log_dir, exist_ok=True)
        
        callbacks.append(tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        ))
    
    # Custom diversity monitoring
    callbacks.append(DiversityMonitorCallback())
    
    return callbacks

class DiversityMonitorCallback(tf.keras.callbacks.Callback):
    """
    Custom callback to monitor prediction diversity during training
    """
    
    def __init__(self):
        super().__init__()
        self.diversities = []
        
    def on_epoch_end(self, epoch, logs=None):
        if self.validation_data is None:
            return
            
        # Get predictions on validation set
        val_pred = self.model.predict(self.validation_data[0], verbose=0)
        
        # Calculate diversity metrics
        pred_variance = np.var(val_pred)
        unique_preds = len(np.unique(np.round(val_pred, 4)))
        
        # Store diversity
        self.diversities.append(pred_variance)
        
        # Log diversity metrics
        if logs is not None:
            logs['pred_variance'] = pred_variance
            logs['unique_predictions'] = unique_preds
        
        # Print diversity info
        
def diagnose_prediction_diversity(y_pred, y_true):
    """
    Diagnose prediction diversity - ADD THIS FUNCTION
    """
    # Remove masked values
    mask = y_true != -1000.0
    y_pred_valid = y_pred[mask]#.flatten()
    y_true_valid = y_true[mask]#.flatten()
    
    metrics = {
        'prediction_variance': float(np.var(y_pred_valid)),
        'unique_predictions': len(np.unique(np.round(y_pred_valid, 4))),
        'total_predictions': len(y_pred_valid),
        'prediction_mean': float(np.mean(y_pred_valid)),
        'prediction_std': float(np.std(y_pred_valid)),
    }
    
    # Discrimination gap
    if len(np.unique(y_true_valid)) > 1:
        pos_preds = y_pred_valid[y_true_valid == 1]
        neg_preds = y_pred_valid[y_true_valid == 0]
        
        if len(pos_preds) > 0 and len(neg_preds) > 0:
            metrics['discrimination_gap'] = float(np.mean(pos_preds) - np.mean(neg_preds))
        else:
            metrics['discrimination_gap'] = 0.0
    else:
        metrics['discrimination_gap'] = 0.0
    
    return metrics
        
"""
Analysis: Why Models Produce Consistent/Similar Predictions
===========================================================

This is a MAJOR problem that indicates the model isn't learning meaningful patterns.
Let's analyze the causes and solutions.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# PROBLEM ANALYSIS
# ================

def analyze_prediction_consistency():
    """
    Common reasons why cycling predictions become too consistent:
    """
    
    reasons = {
        "1. Class Imbalance Collapse": {
            "description": "Model learns to predict the majority class",
            "example": "If 85% of outcomes are 'lose', model predicts ~0.15 for everyone",
            "symptom": "All predictions cluster around class proportion (e.g., 0.15-0.20)",
            "severity": "High - model not learning individual differences"
        },
        
        "2. Feature Homogeneity": {
            "description": "All riders look similar to the model",
            "example": "Poor feature engineering makes riders indistinguishable",
            "symptom": "Similar predictions for very different riders",
            "severity": "High - fundamental data issue"
        },
        
        "3. Sequence Pooling Issues": {
            "description": "Global pooling loses individual race context",
            "example": "GlobalAveragePooling1D averages away race-specific patterns",
            "symptom": "Same rider gets similar predictions across all races",
            "severity": "Medium - architectural issue"
        },
        
        "4. Insufficient Model Capacity": {
            "description": "Model too simple to capture complex patterns",
            "example": "Single dense layer can't model rider-race interactions",
            "symptom": "Predictions don't vary with race characteristics",
            "severity": "Medium - needs more complex architecture"
        },
        
        "5. Optimization Issues": {
            "description": "Model stuck in local minima",
            "example": "Learning rate too high, converges to average prediction",
            "symptom": "Loss decreases but predictions don't diversify",
            "severity": "Medium - training issue"
        }
    }
    
    return reasons

# DIAGNOSTIC TOOLS
# ================

def diagnose_prediction_issues(model, X_test, y_test):
    """
    Comprehensive diagnosis of prediction consistency issues
    """
    
    print("🔍 PREDICTION CONSISTENCY DIAGNOSIS")
    print("=" * 50)
    
    # Get predictions
    predictions = model.predict(X_test)
    
    # Remove masked values
    mask = y_test != -1000.0
    y_true_valid = y_test[mask]
    y_pred_valid = predictions[mask]
    
    # 1. BASIC STATISTICS
    print("\n1. BASIC PREDICTION STATISTICS")
    print(f"   Prediction range: [{y_pred_valid.min():.4f}, {y_pred_valid.max():.4f}]")
    print(f"   Prediction mean: {y_pred_valid.mean():.4f}")
    print(f"   Prediction std: {y_pred_valid.std():.4f}")
    print(f"   True positive rate: {y_true_valid.mean():.4f}")
    
    # 2. DISTRIBUTION ANALYSIS
    print("\n2. PREDICTION DISTRIBUTION")
    bins = np.linspace(0, 1, 11)
    hist, _ = np.histogram(y_pred_valid, bins=bins)
    for i in range(len(bins)-1):
        print(f"   [{bins[i]:.1f}-{bins[i+1]:.1f}]: {hist[i]:5d} predictions")
    
    # 3. CONSISTENCY CHECKS
    print("\n3. CONSISTENCY ANALYSIS")
    
    # Check if predictions are too similar
    pred_variance = np.var(y_pred_valid)
    if pred_variance < 0.01:
        print("   ⚠️  CRITICAL: Very low prediction variance!")
        print("   🔥 Model is predicting almost the same value for everyone")
    elif pred_variance < 0.05:
        print("   ⚠️  WARNING: Low prediction variance")
        print("   💡 Model may not be learning individual differences")
    else:
        print("   ✅ Good: Predictions have reasonable variance")
    
    # Check for mode collapse
    unique_preds = len(np.unique(np.round(y_pred_valid, 3)))
    total_preds = len(y_pred_valid)
    if unique_preds < total_preds * 0.1:
        print("   ⚠️  CRITICAL: Mode collapse detected!")
        print(f"   🔥 Only {unique_preds} unique predictions out of {total_preds}")
    
    # 4. FEATURE IMPORTANCE
    print("\n4. FEATURE SENSITIVITY TEST")
    original_loss = model.evaluate(X_test, y_test, verbose=0)[0]
    
    # Test sensitivity to feature changes
    for i, feature_name in enumerate(['rider_features', 'race_features', 'profiles']):
        if i < len(X_test):
            X_test_modified = X_test.copy()
            X_test_modified[i] = np.random.normal(0, 1, X_test_modified[i].shape)
            modified_loss = model.evaluate(X_test_modified, y_test, verbose=0)[0]
            sensitivity = abs(modified_loss - original_loss) / original_loss
            
            if sensitivity < 0.01:
                print(f"   ⚠️  {feature_name}: Very low sensitivity ({sensitivity:.4f})")
                print("   💡 Model may not be using this feature effectively")
            else:
                print(f"   ✅ {feature_name}: Good sensitivity ({sensitivity:.4f})")
    
    return {
        'pred_variance': pred_variance,
        'unique_predictions': unique_preds,
        'total_predictions': total_preds,
        'mean_prediction': y_pred_valid.mean(),
        'std_prediction': y_pred_valid.std()
    }

# SOLUTION 1: BETTER ARCHITECTURE FOR DIVERSITY
# =============================================

class DiversityEnhancedTransformer(tf.keras.Model):
    """
    Transformer designed to produce diverse predictions
    """
    
    def __init__(self, d_model=128, num_heads=8, **kwargs):
        super().__init__(**kwargs)
        
        self.d_model = d_model
        
        # SOLUTION: Individual race processing (not pooled)
        self.race_specific_processing = True
        
        # Feature processors with higher capacity
        self.rider_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(d_model, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dense(d_model//2, activation='relu'),
        ])
        
        self.race_processor = tf.keras.Sequential([
            tf.keras.layers.Dense(d_model, activation='relu'),
            tf.keras.layers.LayerNormalization(),
            tf.keras.layers.Dense(d_model//2, activation='relu'),
        ])
        
        # SOLUTION: Multi-head attention for rider-race interactions
        self.rider_race_attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model//num_heads
        )
        
        # SOLUTION: Separate processing for each race
        self.race_specific_layers = []
        for race_idx in range(21):  # 21 races
            race_layer = tf.keras.Sequential([
                tf.keras.layers.Dense(d_model//2, activation='relu'),
                tf.keras.layers.Dropout(0.1),
                tf.keras.layers.Dense(d_model//4, activation='relu'),
                tf.keras.layers.Dense(1, activation='sigmoid')
            ], name=f'race_{race_idx}_predictor')
            self.race_specific_layers.append(race_layer)
        
        # SOLUTION: Diversity regularization
        self.diversity_weight = 0.01
        
    def call(self, inputs, training=None):
        # Process features
        rider_features = self.rider_processor(inputs[0], training=training)
        race_features = self.race_processor(inputs[1], training=training)
        
        # Rider-race interactions through attention
        interactions = self.rider_race_attention(
            rider_features, race_features, training=training
        )
        
        # Combine features
        combined = tf.keras.layers.Concatenate()([
            rider_features, race_features, interactions
        ])
        
        # SOLUTION: Race-specific predictions
        race_predictions = []
        for race_idx, race_layer in enumerate(self.race_specific_layers):
            # Add race-specific context
            race_context = combined[:, race_idx:race_idx+1, :]  # Specific race context
            race_pred = race_layer(race_context, training=training)
            race_predictions.append(race_pred)
        
        # Stack predictions
        predictions = tf.stack(race_predictions, axis=1)
        
        # SOLUTION: Add diversity regularization during training
        if training:
            self.add_diversity_loss(predictions)
        
        return predictions
    
    def add_diversity_loss(self, predictions):
        """Add regularization to encourage diverse predictions"""
        # Encourage predictions to vary across races
        pred_variance = tf.reduce_mean(tf.math.reduce_variance(predictions, axis=1))
        diversity_loss = -self.diversity_weight * pred_variance
        self.add_loss(diversity_loss)

# SOLUTION 2: BETTER LOSS FUNCTION
# ================================

def diversity_aware_focal_loss(alpha=0.25, gamma=2.0, diversity_weight=0.01):
    """
    Focal loss with diversity regularization
    """
    def loss_fn(y_true, y_pred):
        # Standard focal loss
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        mask = tf.cast(tf.not_equal(y_true, -1000.0), tf.float32)
        
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-8, 1 - 1e-8)
        
        ce = -y_true * tf.math.log(y_pred_clipped) - (1 - y_true) * tf.math.log(1 - y_pred_clipped)
        p_t = tf.where(tf.equal(y_true, 1), y_pred_clipped, 1 - y_pred_clipped)
        alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        focal_weight = alpha_t * tf.pow(1 - p_t, gamma)
        
        focal_loss = focal_weight * ce
        masked_loss = focal_loss * mask
        
        # SOLUTION: Add diversity regularization
        # Encourage predictions to vary across the sequence
        pred_variance = tf.reduce_mean(tf.math.reduce_variance(y_pred, axis=1))
        diversity_bonus = diversity_weight * pred_variance
        
        main_loss = tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-8)
        
        return main_loss - diversity_bonus
    
    return loss_fn

# SOLUTION 3: BETTER TRAINING STRATEGY
# ====================================

def diversity_focused_training():
    """
    Training strategy to encourage diverse predictions
    """
    
    # SOLUTION: Curriculum learning - start with easier examples
    def curriculum_scheduler(epoch):
        if epoch < 10:
            return 0.001  # Higher learning rate for initial diversity
        elif epoch < 20:
            return 0.0005
        else:
            return 0.0001
    
    # SOLUTION: Custom callback to monitor diversity
    class DiversityMonitor(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            # Get predictions on validation set
            val_pred = self.model.predict(self.validation_data[0], verbose=0)
            
            # Calculate diversity metrics
            pred_variance = np.var(val_pred)
            unique_preds = len(np.unique(np.round(val_pred, 3)))
            
            print(f"\n   Prediction variance: {pred_variance:.6f}")
            print(f"   Unique predictions: {unique_preds}")
            
            # Warning if diversity is too low
            if pred_variance < 0.01:
                print("   ⚠️  WARNING: Low prediction diversity!")
            
            logs['pred_variance'] = pred_variance
            logs['unique_predictions'] = unique_preds
    
    callbacks = [
        tf.keras.callbacks.LearningRateScheduler(curriculum_scheduler),
        DiversityMonitor(),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=15,
            restore_best_weights=True
        )
    ]
    
    return callbacks

# SOLUTION 4: FEATURE ENGINEERING FOR DIVERSITY
# =============================================

def create_diverse_features(X_rider, X_race):
    """
    Engineer features that encourage diverse predictions
    """
    
    # SOLUTION: Rider-race interaction features
    interactions = []
    
    # Rider strength vs race difficulty
    rider_strength = X_rider[:, :, 0]  # Assuming first feature is strength
    race_difficulty = X_race[:, :, 0]  # Assuming first feature is difficulty
    
    strength_difficulty_ratio = rider_strength / (race_difficulty + 1e-8)
    interactions.append(strength_difficulty_ratio)
    
    # Rider specialization vs race type
    rider_climbing = X_rider[:, :, 1]  # Assuming climbing ability
    race_climbing = X_race[:, :, 1]    # Assuming climbing requirement
    
    climbing_match = rider_climbing * race_climbing
    interactions.append(climbing_match)
    
    # Historical performance in similar races
    # (This would require more complex feature engineering)
    
    return tf.stack(interactions, axis=-1)

# SOLUTION 5: EVALUATION METRICS FOR DIVERSITY
# ============================================

def evaluate_prediction_diversity(y_pred, y_true):
    """
    Metrics to assess if predictions are appropriately diverse
    """
    
    # Remove masked values
    mask = y_true != -1000.0
    y_pred_valid = y_pred[mask]
    y_true_valid = y_true[mask]
    
    metrics = {}
    
    # 1. Prediction variance
    metrics['prediction_variance'] = np.var(y_pred_valid)
    
    # 2. Effective number of unique predictions
    unique_preds = len(np.unique(np.round(y_pred_valid, 3)))
    total_preds = len(y_pred_valid)
    metrics['prediction_uniqueness'] = unique_preds / total_preds
    
    # 3. Discrimination ability
    # How well does the model separate positive and negative cases?
    pos_preds = y_pred_valid[y_true_valid == 1]
    neg_preds = y_pred_valid[y_true_valid == 0]
    
    if len(pos_preds) > 0 and len(neg_preds) > 0:
        metrics['discrimination_gap'] = np.mean(pos_preds) - np.mean(neg_preds)
    else:
        metrics['discrimination_gap'] = 0
    
    # 4. Calibration
    # Are predictions well-calibrated?
    bins = np.linspace(0, 1, 11)
    bin_indices = np.digitize(y_pred_valid, bins) - 1
    
    calibration_error = 0
    for i in range(len(bins)-1):
        bin_mask = bin_indices == i
        if np.sum(bin_mask) > 0:
            bin_accuracy = np.mean(y_true_valid[bin_mask])
            bin_confidence = np.mean(y_pred_valid[bin_mask])
            calibration_error += np.abs(bin_accuracy - bin_confidence)
    
    metrics['calibration_error'] = calibration_error / len(bins)
    
    return metrics

def save_model_modern(model, timestamp, config):
    """
    Save modern model with comprehensive metadata
    
    Args:
        model: Trained model
        timestamp: Timestamp for saving
        config: Configuration dictionary
    """
    import json
    
    # Create save directory
    save_dir = f'models/modern_model/{timestamp}'
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    # model_path = f'{save_dir}/model.h5'
    # model.save(model_path)
    
    # Save weights separately for compatibility
    model_path = f'{save_dir}/model'
    model.save(model_path, save_format='tf')
    
    # Save configuration
    # config_path = f'{save_dir}/config.json'
    # with open(config_path, 'w') as f:
    #     json.dump(config, f, indent=2, default=str)
    
    # # Save model architecture
    # architecture_path = f'{save_dir}/architecture.json'
    # with open(architecture_path, 'w') as f:
    #     f.write(model.to_json())
    
    # Create model info
    info = {
        'timestamp': timestamp,
        'model_type': 'modern_transformer',
        'total_params': model.count_params(),
        'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
        'tensorflow_version': tf.__version__,
        'save_time': datetime.now().isoformat()
    }
    
    info_path = f'{save_dir}/model_info.json'
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2, default=str)
    
    print(f"✅ Model saved successfully to {save_dir}")
    print(f"   - Model file: {model_path}")
   # print(f"   - Weights file: {weights_path}")
    #print(f"   - Configuration: {config_path}")
    print(f"   - Total parameters: {info['total_params']:,}")

# MAIN RECOMMENDATIONS
# ===================

def main_solutions_summary():
    """
    Key solutions to fix consistent predictions
    """
    
    solutions = {
        "Architecture Changes": [
            "Use race-specific prediction layers (not global pooling)",
            "Add rider-race interaction modeling",
            "Increase model capacity for individual differences",
            "Use diversity regularization"
        ],
        
        "Loss Function": [
            "Use focal loss to handle class imbalance",
            "Add diversity regularization term",
            "Monitor prediction variance during training"
        ],
        
        "Training Strategy": [
            "Use curriculum learning",
            "Monitor diversity metrics",
            "Use AUC metrics instead of accuracy",
            "Adjust learning rate for diversity"
        ],
        
        "Feature Engineering": [
            "Create rider-race interaction features",
            "Add race-specific context",
            "Use relative features (rider vs field)",
            "Engineer competition-specific features"
        ]
    }
    
    return solutions

if __name__ == "__main__":
    print("🎯 PREDICTION CONSISTENCY PROBLEM ANALYSIS")
    print("=" * 60)
    
    reasons = analyze_prediction_consistency()
    solutions = main_solutions_summary()
    
    print("\n📊 COMMON CAUSES:")
    for cause, details in reasons.items():
        print(f"\n{cause}")
        print(f"   Problem: {details['description']}")
        print(f"   Example: {details['example']}")
        print(f"   Severity: {details['severity']}")
    
    print("\n🔧 RECOMMENDED SOLUTIONS:")
    for category, solution_list in solutions.items():
        print(f"\n{category}:")
        for solution in solution_list:
            print(f"   • {solution}")
    
    print("\n🎯 NEXT STEPS:")
    print("1. Run diagnostic on your current model")
    print("2. Implement race-specific prediction layers")
    print("3. Add diversity regularization")
    print("4. Monitor prediction variance during training")
    print("5. Use better feature engineering for rider-race interactions")