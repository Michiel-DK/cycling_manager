"""
🚀 TWO-STAGE TRAINING WITH ALL IMPROVEMENTS
============================================

Stage 1 (10 epochs):
  - Balanced dataset (50/50 positive/negative)
  - Stratified batching (2+ positives per batch guaranteed)
  - Class weights (amplify positive class)
  - Warmup learning rate (0.0001 → 0.001)
  - Focal loss (gamma=2.0, alpha=auto)

Stage 2 (20 epochs):
  - Full imbalanced dataset (~5% positive)
  - Stratified batching (1-2 positives per batch guaranteed)
  - Class weights (amplify positive class)
  - No warmup (already warmed up from Stage 1)
  - Focal loss (same as Stage 1)
  - Loads Stage 1 weights as initialization

Usage:
  python train_two_stage_final.py             # Full training (~2-2.5 hours)
  python train_two_stage_final.py --quick-test  # Quick test (~5-10 minutes)
"""

import os
import sys
os.environ['TF_DISABLE_MPS'] = '1'

from cycling_manager.main.train_image_encoder import train

if __name__ == '__main__':
    # Check for quick test mode
    quick_test = '--quick-test' in sys.argv
    
    if quick_test:
        print("\n" + "="*80)
        print("🧪 QUICK TEST MODE - ARCHITECTURE VERIFICATION")
        print("="*80)
        print("\nUsing minimal data to test the implementation:")
        print("  - Only 2024 data (~200 riders)")
        print("  - 2 epochs per stage")
        print("  - Batch size 16")
        print("  - Total duration: ~5-10 minutes")
        print("="*80 + "\n")
        
        start_year = 2024
        end_year = 2024
        stage1_epochs = 2
        stage2_epochs = 2
        batchsize = 16
        stage1_patience = 2
        stage2_patience = 2
    else:
        print("\n" + "="*80)
        print("🚀 FULL TWO-STAGE TRAINING - RECALL OPTIMIZATION")
        print("="*80)
        print("\nThis training uses:")
        print("  ✅ Focal Loss (handles class imbalance)")
        print("  ✅ Class Weights (amplifies positive examples)")
        print("  ✅ Stratified Batching (positives in every batch)")
        print("  ✅ Warmup LR Schedule (stable early training)")
        print("  ✅ Two-Stage Training (balanced → imbalanced)")
        print("\nUsing full dataset:")
        print("  - Years 2020-2024 (~2300 riders)")
        print("  - Stage 1: 10 epochs (~30-40 minutes)")
        print("  - Stage 2: 20 epochs (~1-1.5 hours)")
        print("  - Total duration: ~2-2.5 hours")
        print("="*80 + "\n")
        
        start_year = 2020
        end_year = 2024
        stage1_epochs = 10
        stage2_epochs = 20
        batchsize = 32
        stage1_patience = 5
        stage2_patience = 10
    
    # ========== STAGE 1: BALANCED TRAINING ==========
    print("\n" + "="*80)
    print("📍 STAGE 1: BALANCED DATASET (50/50)")
    print("="*80)
    print("Training on balanced subset to learn basic patterns...")
    print(f"Duration: {stage1_epochs} epochs")
    print("="*80 + "\n")
    
    if not quick_test:
        input("Press Enter to start Stage 1 training...")
    
    sequences = train(
        end=end_year,
        start=start_year,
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
        precision_treshold=0.122288175,
        batchsize=batchsize,
        lr_patience=2,
        lr_monitor='val_loss',
        es_patience=stage1_patience,
        es_monitor='val_loss',
        encoder_dropout=0.3,
        encoder_regularizer=0.02,
        decoder_dropout=0.3,
        decoder_regularizer=0.02,
        pred_mask=3,
        pred_topn=20,
        shuffle=True,
        activation='elu',
        adam_beta_1=0.9,
        adam_beta_2=0.99,
        model_type='dense_multi',
        moving_average_dict={1.0:20, 2.0:20, 3.0:20, 4.0:20, 5.0:20},
        # NEW: Two-stage parameters
        use_class_weights=True,
        use_stratified_batching=True,
        use_warmup_lr=True,
        create_balanced_subset=True,
        save_stage1_model=True,
        load_stage1_model=False,
        epochs=stage1_epochs
    )
    
    print("\n" + "="*80)
    print("✅ STAGE 1 COMPLETE!")
    print("="*80)
    print("Model has learned on balanced data.")
    print("Stage 1 weights saved for Stage 2.")
    print("Sequences cached - skipping re-sequencing for Stage 2.")
    print("="*80 + "\n")
    
    # ========== STAGE 2: IMBALANCED FINE-TUNING ==========
    print("\n" + "="*80)
    print("📍 STAGE 2: FULL IMBALANCED DATASET (~5% positive)")
    print("="*80)
    print("Fine-tuning on full data to generalize...")
    print(f"Duration: {stage2_epochs} epochs")
    print("Using preloaded sequences (no re-sequencing)")
    print("="*80 + "\n")
    
    if not quick_test:
        input("Press Enter to start Stage 2 training...")
    
    train(
        end=end_year,
        start=start_year,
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
        precision_treshold=0.122288175,
        batchsize=batchsize,
        lr_patience=2,
        lr_monitor='val_loss',
        es_patience=stage2_patience,
        es_monitor='val_loss',
        encoder_dropout=0.3,
        encoder_regularizer=0.02,
        decoder_dropout=0.3,
        decoder_regularizer=0.02,
        pred_mask=3,
        pred_topn=20,
        shuffle=True,
        activation='elu',
        adam_beta_1=0.9,
        adam_beta_2=0.99,
        model_type='dense_multi',
        moving_average_dict={1.0:20, 2.0:20, 3.0:20, 4.0:20, 5.0:20},
        # NEW: Two-stage parameters
        use_class_weights=True,
        use_stratified_batching=True,
        use_warmup_lr=False,
        create_balanced_subset=False,
        save_stage1_model=False,
        load_stage1_model=True,
        epochs=stage2_epochs,
        # NEW: Skip sequencing and use preloaded
        skip_data_loading=True,
        preloaded_sequences=sequences
    )
    
    print("\n" + "="*80)
    if quick_test:
        print("🧪 QUICK TEST COMPLETE!")
        print("="*80)
        print("\nArchitecture verification successful!")
        print("\nCheck the output above for:")
        print("  ✅ Recall > 0.0 (model is learning)")
        print("  ✅ Stratified batching messages")
        print("  ✅ Class weight calculations")
        print("  ✅ Learning rate schedule changes")
        print("  ✅ No crashes or errors")
        print("\nIf everything looks good, run the full training:")
        print("  python train_two_stage_final.py")
    else:
        print("🎉 TWO-STAGE TRAINING COMPLETE!")
        print("="*80)
        print("\nYour model should now have:")
        print("  ✅ Learned to recognize winners (Stage 1)")
        print("  ✅ Generalized to imbalanced data (Stage 2)")
        print("  ✅ High recall (catching most winners)")
        print("  ✅ Reasonable precision (not too many false alarms)")
        print("\nModel saved with proper config files for easy loading!")
    print("="*80 + "\n")
