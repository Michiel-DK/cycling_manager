"""
S23: Model diagnostics — where does information die?

Loads the last trained model, runs test data through it, and extracts:
1. Encoder embeddings (32-dim) — are riders differentiated?
2. Per-layer activation stats — where does variance collapse?
3. Stage-wise predictions — does the decoder use stage features?

Usage: python diagnose_model.py
"""
import os
os.environ['TF_DISABLE_MPS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import tensorflow as tf
tf.config.run_functions_eagerly(True)

from cycling_manager.main.train_image_encoder import preproc, get_seq
from cycling_manager.models.image_encoder_base import CyclingModel

print("=" * 60)
print("S23: MODEL DIAGNOSTICS")
print("=" * 60)

# 1. Load data (same as training)
print("\nLoading data...")
df, train, val, test = preproc(2025, 2020)

print("\nBuilding train sequences (for model shape)...")
X_decoder_num_train, y_decoder_train, X_encoder_num_train, X_profile_decoder_train, X_finish_decoder_train, X_profile_encoder_train, X_finish_encoder_train, y_img_encoder_train, _ = \
    get_seq(df, train, maxlen_num=15, maxlen_img=15, img=True, binary='binary', y_encoder=False, num_cap=999, img_cap=999, resnet=False)

print("\nBuilding test sequences...")
X_decoder_num_test, y_decoder_test, X_encoder_num_test, X_profile_decoder_test, X_finish_decoder_test, X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test, _ = \
    get_seq(df, test, maxlen_num=15, maxlen_img=15, img=True, binary='binary', y_encoder=False, num_cap=999, img_cap=999, resnet=False)

# Pad test decoder to 21 stages to match model
from cycling_manager.params import MASK_VALUE
pad_value = 21
if y_decoder_test.shape[1] < pad_value:
    X_decoder_num_test = tf.keras.utils.pad_sequences(X_decoder_num_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
    X_profile_decoder_test = tf.keras.utils.pad_sequences(X_profile_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
    X_finish_decoder_test = tf.keras.utils.pad_sequences(X_finish_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
    y_decoder_test = tf.keras.utils.pad_sequences(y_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)

print(f"Test set: {X_encoder_num_test.shape[0]} riders, encoder={X_encoder_num_test.shape}, decoder={X_decoder_num_test.shape}")

# 2. Build model with TRAIN shapes (21 stages) and load weights
print("\nBuilding model...")
cm = CyclingModel(
    X_decoder_num_ls=X_decoder_num_train,
    y_decoder_ls=y_decoder_train,
    X_encoder_num_ls=X_encoder_num_train,
    X_profile_decoder_ls=X_profile_decoder_train,
    X_finish_decoder_ls=X_finish_decoder_train,
    X_profile_encoder_ls=X_profile_encoder_train,
    X_finish_encoder_ls=X_finish_encoder_train,
    y_img_encoder_ls=y_img_encoder_train,
    encoder_dropout=0.385,
    encoder_regularizer=0.01,
    decoder_dropout=0.255,
    decoder_regularizer=0.01,
    activation='relu',
)
cm.fetch_pretrained_model(train=False)
cm.model = cm.build_model()

# Load latest weights
weights_path = 'models/full_model/20260425-162721_complete/model_weights.h5'
print(f"Loading weights from {weights_path}")
try:
    cm.model.load_weights(weights_path)
    print("Weights loaded successfully")
except Exception as e:
    print(f"WARNING: Could not load weights: {e}")
    print("Running diagnostics with UNTRAINED model — architecture analysis only")
    print("(To get meaningful embeddings, run as part of training pipeline)")

print(f"Model: {len(cm.model.layers)} layers")

# 3. Create sub-models for intermediate outputs
inputs = cm.model.inputs
full_output = cm.model.output

# Find key layers
layer_names = [l.name for l in cm.model.layers]
print(f"\nAll layers: {len(layer_names)}")
for i, l in enumerate(cm.model.layers):
    if any(k in l.name for k in ['lstm', 'repeat', 'dense', 'concat', 'dropout']):
        try:
            shape = l.output.shape
        except:
            shape = '?'
        print(f"  [{i:3d}] {l.name:40s} {shape}")

# 4. Get predictions
print("\n" + "=" * 60)
print("PREDICTIONS ANALYSIS")
print("=" * 60)

test_inputs = [X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test,
               X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test]

preds = cm.model.predict(test_inputs, verbose=0)
preds_flat = preds.squeeze()

# S23-4: Stage-wise analysis
print(f"\nPrediction shape: {preds.shape}")
print(f"Overall: min={preds.min():.4f} max={preds.max():.4f} mean={preds.mean():.4f} std={preds.std():.6f}")

# Per-stage stats
print(f"\nPer-stage prediction stats:")
for stage in range(min(21, preds_flat.shape[1])):
    col = preds_flat[:, stage]
    valid = col[col > 0.001]  # exclude padded
    if len(valid) > 0:
        print(f"  Stage {stage+1:2d}: mean={valid.mean():.4f} std={valid.std():.6f} min={valid.min():.4f} max={valid.max():.4f}")

# Are predictions identical across stages for same rider?
rider_stage_variance = np.var(preds_flat, axis=1)
print(f"\nPer-rider variance across stages:")
print(f"  mean={rider_stage_variance.mean():.8f} max={rider_stage_variance.max():.8f}")
if rider_stage_variance.mean() < 1e-6:
    print(f"  → FLAT: predictions are nearly identical across stages (RepeatVector dominates)")
else:
    print(f"  → VARYING: decoder features add stage-specific signal")

# Per-rider stats
rider_means = preds_flat.mean(axis=1)
print(f"\nPer-rider mean prediction:")
print(f"  min={rider_means.min():.4f} max={rider_means.max():.4f} std={rider_means.std():.6f}")
print(f"  Spread: {rider_means.max() - rider_means.min():.6f}")

# S23-1: Encoder embedding analysis
print("\n" + "=" * 60)
print("ENCODER EMBEDDING ANALYSIS")
print("=" * 60)

# Find the RepeatVector layer — the output just before it is the encoder embedding
repeat_layer = None
for l in cm.model.layers:
    if 'repeat' in l.name.lower():
        repeat_layer = l
        break

if repeat_layer:
    # Get the layer that feeds into RepeatVector
    # RepeatVector input = encoder output (32-dim)
    encoder_output_model = tf.keras.Model(inputs=inputs, outputs=repeat_layer.input)
    encoder_embeddings = encoder_output_model.predict(test_inputs, verbose=0)

    print(f"Encoder embedding shape: {encoder_embeddings.shape}")
    print(f"  mean={encoder_embeddings.mean():.4f} std={encoder_embeddings.std():.4f}")
    print(f"  min={encoder_embeddings.min():.4f} max={encoder_embeddings.max():.4f}")

    # Per-dimension stats
    dim_stds = encoder_embeddings.std(axis=0)
    print(f"\nPer-dimension std: min={dim_stds.min():.6f} max={dim_stds.max():.6f} mean={dim_stds.mean():.6f}")
    print(f"  Dimensions with std < 0.01 (collapsed): {(dim_stds < 0.01).sum()}/{len(dim_stds)}")
    print(f"  Dimensions with std > 0.1 (active): {(dim_stds > 0.1).sum()}/{len(dim_stds)}")

    # Cosine similarity between riders
    from sklearn.metrics.pairwise import cosine_similarity
    cos_sim = cosine_similarity(encoder_embeddings)
    np.fill_diagonal(cos_sim, np.nan)

    print(f"\nPairwise cosine similarity between riders:")
    print(f"  mean={np.nanmean(cos_sim):.4f} std={np.nanstd(cos_sim):.4f}")
    print(f"  min={np.nanmin(cos_sim):.4f} max={np.nanmax(cos_sim):.4f}")

    if np.nanmean(cos_sim) > 0.95:
        print(f"  → COLLAPSED: all riders have nearly identical embeddings!")
    elif np.nanmean(cos_sim) > 0.8:
        print(f"  → SIMILAR: riders are somewhat differentiated but not strongly")
    else:
        print(f"  → DIFFERENTIATED: encoder is separating riders well")

    # Top 5 most unique riders (lowest avg similarity)
    avg_sim = np.nanmean(cos_sim, axis=1)
    most_unique = np.argsort(avg_sim)[:5]
    most_similar = np.argsort(avg_sim)[-5:]

    print(f"\nMost unique riders (lowest avg cosine sim):")
    for idx in most_unique:
        rider_name = test.iloc[idx]['name'] if idx < len(test) else f"rider_{idx}"
        print(f"  {rider_name}: avg_sim={avg_sim[idx]:.4f}")

    print(f"\nMost typical riders (highest avg cosine sim):")
    for idx in most_similar:
        rider_name = test.iloc[idx]['name'] if idx < len(test) else f"rider_{idx}"
        print(f"  {rider_name}: avg_sim={avg_sim[idx]:.4f}")

else:
    print("RepeatVector layer not found!")

print("\n" + "=" * 60)
print("DIAGNOSTICS COMPLETE")
print("=" * 60)
