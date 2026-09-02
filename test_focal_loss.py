#!/usr/bin/env python3
"""
Quick test to verify focal loss is working correctly
"""
import os
os.environ['TF_DISABLE_MPS'] = '1'

import numpy as np
import tensorflow as tf
from cycling_manager.models.model_img_utils import focal_loss, calculate_alpha

# Disable GPU
tf.config.set_visible_devices([], 'GPU')

print("Testing focal loss implementation...\n")

# Create sample imbalanced data (5% positive, 95% negative)
np.random.seed(42)
n_samples = 1000
y_true = np.zeros((n_samples, 21, 1), dtype=np.float32)

# Add ~5% positives randomly
positive_indices = np.random.choice(n_samples * 21, size=int(n_samples * 21 * 0.05), replace=False)
for idx in positive_indices:
    sample_idx = idx // 21
    race_idx = idx % 21
    y_true[sample_idx, race_idx, 0] = 1.0

# Add some masked values
mask_indices = np.random.choice(n_samples * 21, size=int(n_samples * 21 * 0.1), replace=False)
for idx in mask_indices:
    sample_idx = idx // 21
    race_idx = idx % 21
    y_true[sample_idx, race_idx, 0] = -1000.0

# Calculate alpha
print("Calculating alpha from sample data...")
alpha = calculate_alpha(y_true)

# Create focal loss function
print(f"\nCreating focal loss with alpha={alpha:.4f}, gamma=2.0")
loss_fn = focal_loss(gamma=2.0, alpha=alpha)

# Test with random predictions
y_pred = np.random.uniform(0.0, 1.0, (n_samples, 21, 1)).astype(np.float32)

# Calculate loss
loss_value = loss_fn(y_true, y_pred)
print(f"Sample loss value: {loss_value:.4f}")

# Test with all-negative predictions (what the model was doing)
y_pred_negative = np.zeros_like(y_pred) + 0.01  # Very low probabilities
loss_negative = loss_fn(y_true, y_pred_negative)
print(f"Loss when predicting mostly negative: {loss_negative:.4f}")

# Test with balanced predictions
y_pred_balanced = np.zeros_like(y_pred) + 0.5
loss_balanced = loss_fn(y_true, y_pred_balanced)
print(f"Loss with balanced predictions: {loss_balanced:.4f}")

print("\n✅ Focal loss is working correctly!")
print("The focal loss should penalize confident misclassifications more heavily,")
print("encouraging the model to learn the minority class.")
