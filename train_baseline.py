"""
S8 + S9: Retrain baseline after all fixes.

Runs two experiments back-to-back with shared sequencing:
  1. Single-stage training (S8)
  2. Two-stage training (S9)

Both log to MLflow experiment 'baseline_after_fixes' with different run names.
Prediction artifacts ({tour}_3_full, _3_counts, _means_3) are saved and logged.

Usage:
  python train_baseline.py                    # Both single + two-stage
  python train_baseline.py --single-only      # Single-stage only
  python train_baseline.py --two-stage-only   # Two-stage only (needs stage1 weights)
"""

import os
import sys

# Must be set BEFORE importing TensorFlow
os.environ['TF_DISABLE_MPS'] = '1'
os.environ['MLFLOW_EXPERIMENT'] = 'baseline_after_fixes'
os.environ['MODEL_TARGET'] = 'mlflow'

from cycling_manager.main.train_image_encoder import train

# Config from autoencoder_binary_v2 best run (AUC 0.742)
# Key difference from S8: heavy regularization, relu, batch=16, plain BCE,
# NO focal loss, NO class weights, NO stratified batching, NO warmup LR.
# Target changed to top-25 (result < 26) for less class imbalance (~14% vs ~5%).
BASE_CONFIG = dict(
    end=2025,
    start=2020,
    maxlen_num=15,
    maxlen_img=15,
    img=True,
    binary='binary',
    y_encoder=False,
    num_cap=999,
    img_cap=999,
    resnet=False,
    tensorboard=True,
    states=False,
    precision_treshold=0.13,
    batchsize=16,
    lr_patience=3,
    lr_monitor='val_loss',
    es_patience=4,
    es_monitor='val_loss',
    encoder_dropout=0.385,
    encoder_regularizer=0.01,  # S9-run1 used 0.1 (AUC 0.643). Old best actually used 0.01 (default)
    decoder_dropout=0.255,
    decoder_regularizer=0.01,
    pred_mask=3,
    pred_topn=50,
    shuffle=True,
    activation='relu',
    adam_beta_1=0.905,
    adam_beta_2=0.984,
    model_type=os.environ.get('MODEL_TYPE', 'dense_multi'),
    moving_average_dict={1.0: 30, 2.0: 30, 3.0: 30, 4.0: 30, 5.0: 30},
)

if __name__ == '__main__':
    single_only = '--single-only' in sys.argv
    two_stage_only = '--two-stage-only' in sys.argv
    quick_test = '--quick-test' in sys.argv

    if quick_test:
        print("\n" + "=" * 80)
        print("QUICK TEST MODE — minimal data to verify pipeline works")
        print("=" * 80 + "\n")
        BASE_CONFIG['start'] = 2024
        BASE_CONFIG['end'] = 2025
        BASE_CONFIG['batchsize'] = 16

    # ========== S9-3: FOCAL LOSS + CLASS WEIGHTS (masking fixed) ==========
    if not two_stage_only:
        print("\n" + "=" * 80)
        print("S9-3: FOCAL LOSS + CLASS WEIGHTS")
        print("=" * 80)
        print("Focal loss re-enabled (masking now works — -1000 leak fixed)")
        print("Class weights: positives weighted ~6x (auto-calculated)")
        print("NO stratified batching, NO warmup")
        print("=" * 80 + "\n")

        sequences = train(
            **BASE_CONFIG,
            epochs=2 if quick_test else 25,
            use_class_weights=True,   # weight positives ~6x
            use_stratified_batching=False,
            use_warmup_lr=False,
            use_focal_loss=True,  # re-enabled — masking now works
            create_balanced_subset=False,
            save_stage1_model=True,
            load_stage1_model=False,
        )

        print("\n" + "=" * 80)
        print("S8: SINGLE-STAGE COMPLETE")
        print("=" * 80 + "\n")

    # ========== TWO-STAGE (optional) ==========
    if not single_only:
        print("\n" + "=" * 80)
        print("TWO-STAGE TRAINING (old best config + BCE)")
        print("Stage 1: Balanced dataset (50/50)")
        print("Stage 2: Full imbalanced dataset")
        print("=" * 80 + "\n")

        # Stage 1: Balanced
        stage1_sequences = train(
            **BASE_CONFIG,
            epochs=2 if quick_test else 15,
            use_class_weights=False,
            use_stratified_batching=False,
            use_warmup_lr=False,
            use_focal_loss=False,
            create_balanced_subset=True,
            save_stage1_model=True,
            load_stage1_model=False,
        )

        # Stage 2: Full data, load stage 1 weights
        if stage1_sequences is not None:
            train(
                **BASE_CONFIG,
                epochs=2 if quick_test else 20,
                use_class_weights=False,
                use_stratified_batching=False,
                use_warmup_lr=False,
                use_focal_loss=False,
                create_balanced_subset=False,
                save_stage1_model=False,
                load_stage1_model=True,
                skip_data_loading=True,
                preloaded_sequences=stage1_sequences,
            )

        print("\n" + "=" * 80)
        print("S9: TWO-STAGE COMPLETE")
        print("=" * 80 + "\n")

    print("\nDone. Check MLflow at http://localhost:5050 for results.")
    print("Experiment: baseline_after_fixes")
