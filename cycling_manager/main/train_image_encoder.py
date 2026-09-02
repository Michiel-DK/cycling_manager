from cycling_manager.params import MASK_VALUE
from cycling_manager.sequence.sequences_image_encoder import get_full_sequence
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.models.image_encoder_base import *
from cycling_manager.registry_2 import save_model
from cycling_manager.utils import get_top_riders
import os
import random

import numpy as np
import pandas as pd
from datetime import datetime

# Disable MPS (Apple GPU) to avoid Metal shader errors - must be set BEFORE importing TensorFlow
os.environ['TF_DISABLE_MPS'] = '1'

from tensorflow.keras.utils import plot_model

from colorama import Fore, Style

import colored
from colored import stylize

import time

tf.config.run_functions_eagerly(True)


def _get_git_commit():
    """Get current git commit hash for MLflow tracking."""
    try:
        import subprocess
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode().strip()
    except Exception:
        return 'unknown'


def set_global_seed(seed=42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def preproc(end:int,
            start:int):
    
    """
    Get data, preprocess and split into train/val/test
    
    - start: start year
    - end: last year to take into acmean
    
    """
    
    df = preprocess(get_data(local=False))
    train, val, test = split(df, end, start)
    
    
    return df, train, val, test

def get_seq(df, subset, maxlen_num=30, maxlen_img=30, img=True, binary='dense_binary', y_encoder = False, num_cap=999, img_cap=999, resnet=False):
    
    """
    gets sequences for train/val/test:
    
    - df: full df to extract data from
    - subset: df of rider/year/tour
    - maxlen_num: maximum length numerical features
    - maxlen_num: maximum length image features
    - img: include or exclude images
    - binary: True for binary classification, else regression
    - y_encoder: True if include result in encoder
    - num_cap: include races based on finishing positition
    - img_cap: include img based on finishing position
    - resnet: to use pretrained resnet as img processor
    """
    
    X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls, result_positions_ls =\
            get_full_sequence(df, subset, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap,resnet=resnet)
    
    return X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls, result_positions_ls

def get_bias(y_decoder):
    """
    Extracts bias for imbalanced y -> gets included in model
    Accounts for masked values (MASK_VALUE)
    """
    # Get counts but exclude the masked values (MASK_VALUE)
    unique_values, counts = np.unique(y_decoder, return_counts=True)
    
    # Find indices for valid classes (0 and 1)
    zero_idx = np.where(unique_values == 0)[0][0]
    one_idx = np.where(unique_values == 1)[0][0]
    
    # Calculate bias using only valid classes (ignoring MASK_VALUE)
    bias = np.array([np.log(counts[one_idx]/counts[zero_idx])])
    
    print(f"\n bias {bias} for training set")
    
    # Create Keras constant for the bias
    bias_initializer = tf.keras.initializers.Constant(bias)
    
    return bias_initializer

def train(
        end = 2022,
        start = 2021,
        maxlen_num = 30,
        maxlen_img = 30,
        img = True,
        binary = 'multi',
        y_encoder = False,
        num_cap = 999,
        img_cap = 999,
        resnet = False,
        tensorboard = True,
        states = True,
        precision_treshold = 0.09, #added 0.9 for test set
        batchsize = 16,
        lr_patience = 4,
        lr_monitor = 'val_loss',
        es_patience = 9,
        es_monitor = 'val_loss',
        encoder_dropout = 0.3,
        encoder_regularizer = 0.02,
        decoder_dropout = 0.3,
        decoder_regularizer = 0.02,
        pred_mask = 3,
        pred_topn = 20,
        shuffle=True, #try to change
        activation = 'elu',
        adam_beta_1 = 0.9, 
        adam_beta_2 = 0.99,
        model_type = 'dense_multi',
        moving_average_dict = {1.0:20, 2.0:20, 3.0:20, 4.0:20, 5.0:20},
        epochs = 30,  # Number of epochs to train
        # New parameters for two-stage training and imbalanced learning
        use_class_weights = True,
        use_stratified_batching = True,
        use_warmup_lr = True,
        create_balanced_subset = False,
        save_stage1_model = False,
        load_stage1_model = False,
        stage1_model_path = 'models/stage1_model',
        skip_data_loading = False,  # Skip data loading/sequencing (for Stage 2)
        preloaded_sequences = None,  # Dict with preloaded sequences
        seed = 42,  # Random seed for reproducibility
        use_focal_loss = True,  # False = plain BCE (old best config)
        lstm_units = (32, 16),  # (lstm1, lstm2) sizes
        use_skip_connection = False  # Concat encoder feature summary with LSTM output
        ):

        set_global_seed(seed)

        ## get sequences
        time_start = datetime.now()
        timestamp = time.strftime("%Y%m%d-%H%M%S")
    
        if skip_data_loading and preloaded_sequences is not None:
            # Use preloaded sequences (Stage 2)
            print(f"\n{'='*70}")
            print(f"USING PRELOADED SEQUENCES (Stage 2 - skip sequencing)")
            print(f"{'='*70}\n")
            
            # Unpack preloaded sequences
            X_decoder_num_train = preloaded_sequences['X_decoder_num_train']
            y_decoder_train = preloaded_sequences['y_decoder_train']
            X_encoder_num_train = preloaded_sequences['X_encoder_num_train']
            X_profile_decoder_train = preloaded_sequences['X_profile_decoder_train']
            X_finish_decoder_train = preloaded_sequences['X_finish_decoder_train']
            X_profile_encoder_train = preloaded_sequences['X_profile_encoder_train']
            X_finish_encoder_train = preloaded_sequences['X_finish_encoder_train']
            y_img_encoder_train = preloaded_sequences['y_img_encoder_train']
            
            X_decoder_num_val = preloaded_sequences['X_decoder_num_val']
            y_decoder_val = preloaded_sequences['y_decoder_val']
            X_encoder_num_val = preloaded_sequences['X_encoder_num_val']
            X_profile_decoder_val = preloaded_sequences['X_profile_decoder_val']
            X_finish_decoder_val = preloaded_sequences['X_finish_decoder_val']
            X_profile_encoder_val = preloaded_sequences['X_profile_encoder_val']
            X_finish_encoder_val = preloaded_sequences['X_finish_encoder_val']
            y_img_encoder_val = preloaded_sequences['y_img_encoder_val']
            
            X_decoder_num_test = preloaded_sequences['X_decoder_num_test']
            y_decoder_test = preloaded_sequences['y_decoder_test']
            X_encoder_num_test = preloaded_sequences['X_encoder_num_test']
            X_profile_decoder_test = preloaded_sequences['X_profile_decoder_test']
            X_finish_decoder_test = preloaded_sequences['X_finish_decoder_test']
            X_profile_encoder_test = preloaded_sequences['X_profile_encoder_test']
            X_finish_encoder_test = preloaded_sequences['X_finish_encoder_test']
            y_img_encoder_test = preloaded_sequences['y_img_encoder_test']
            
            initial_bias = preloaded_sequences['initial_bias']
            val_bias = preloaded_sequences['val_bias']
            test_bias = preloaded_sequences['test_bias']
            
            # Load dataframes needed for metadata
            train = preloaded_sequences['train_df']
            val = preloaded_sequences['val_df']
            test = preloaded_sequences['test_df']
            
            # No original_sequences needed in Stage 2 (won't return sequences)
            original_sequences = None
            
        else:
            # Normal sequencing (Stage 1 or standalone training)
            df, train, val, test = preproc(end, start)
            
            # train = train.sample(30)
            # test = test.sample(10)
            # val = val.sample(10)
            
            X_decoder_num_train, y_decoder_train, X_encoder_num_train, X_profile_decoder_train, X_finish_decoder_train, X_profile_encoder_train, X_finish_encoder_train, y_img_encoder_train, result_positions_train =\
            get_seq(df, train, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet)
            
            # Store original sequences BEFORE balancing (for Stage 2 reuse)
            original_sequences = {
                'X_decoder_num_train': X_decoder_num_train,
                'y_decoder_train': y_decoder_train,
                'X_encoder_num_train': X_encoder_num_train,
                'X_profile_decoder_train': X_profile_decoder_train,
                'X_finish_decoder_train': X_finish_decoder_train,
                'X_profile_encoder_train': X_profile_encoder_train,
                'X_finish_encoder_train': X_finish_encoder_train,
                'y_img_encoder_train': y_img_encoder_train,
            }
            
            # Create balanced subset if requested (Stage 1 training)
            # This is done AFTER sequence generation by undersampling negatives
            if create_balanced_subset:
                print(f"\n{'='*70}")
                print(f"CREATING BALANCED SUBSET (50/50 positives/negatives)")
                
                # Get valid labels (not masked)
                y_train_flat = y_decoder_train.numpy()[:, 0, 0]  # First timestep, first dimension
                valid_mask = y_train_flat != MASK_VALUE

                # Get indices of positives and negatives
                positive_indices = np.where((valid_mask) & (y_train_flat == 1))[0]
                negative_indices = np.where((valid_mask) & (y_train_flat == 0))[0]
                
                print(f"  Original: {len(positive_indices)} positives, {len(negative_indices)} negatives")
                
                # Sample negatives to match positives
                np.random.seed(42)
                sampled_negative_indices = np.random.choice(
                    negative_indices, 
                    size=len(positive_indices), 
                    replace=False
                )
                
                # Combine indices
                balanced_indices = np.concatenate([positive_indices, sampled_negative_indices])
                np.random.shuffle(balanced_indices)
                
                # Subsample all training arrays (use tf.gather for TensorFlow tensors)
                X_decoder_num_train = tf.gather(X_decoder_num_train, balanced_indices)
                y_decoder_train = tf.gather(y_decoder_train, balanced_indices)
                X_encoder_num_train = tf.gather(X_encoder_num_train, balanced_indices)
                X_profile_decoder_train = tf.gather(X_profile_decoder_train, balanced_indices)
                X_finish_decoder_train = tf.gather(X_finish_decoder_train, balanced_indices)
                X_profile_encoder_train = tf.gather(X_profile_encoder_train, balanced_indices)
                X_finish_encoder_train = tf.gather(X_finish_encoder_train, balanced_indices)
                y_img_encoder_train = tf.gather(y_img_encoder_train, balanced_indices)
                
                # Verify balance
                y_train_flat_new = y_decoder_train.numpy()[:, 0, 0]
                valid_mask_new = y_train_flat_new != MASK_VALUE
                pos_count_new = np.sum((valid_mask_new) & (y_train_flat_new == 1))
                neg_count_new = np.sum((valid_mask_new) & (y_train_flat_new == 0))
                
                print(f"  Balanced: {pos_count_new} positives, {neg_count_new} negatives")
                print(f"  New training size: {len(balanced_indices)} (from {len(y_train_flat)})")
                print(f"{'='*70}\n")
            
            # Generate validation sequences
            X_decoder_num_val, y_decoder_val, X_encoder_num_val, X_profile_decoder_val, X_finish_decoder_val, X_profile_encoder_val, X_finish_encoder_val, y_img_encoder_val, _ =\
            get_seq(df, val, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet)

            val_bias = get_bias(y_decoder_val)

            # Generate test sequences
            X_decoder_num_test, y_decoder_test, X_encoder_num_test, X_profile_decoder_test, X_finish_decoder_test, X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test, _ =\
            get_seq(df, test, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder = y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet)
            
            test_bias = get_bias(y_decoder_test)
            initial_bias = get_bias(y_decoder_train)
        
        # Data quality check: verify class distribution
        valid_y_train = y_decoder_train.numpy()[y_decoder_train.numpy() != MASK_VALUE]
        pos_count = np.sum(valid_y_train == 1)
        neg_count = np.sum(valid_y_train == 0)
        pos_ratio = pos_count / len(valid_y_train) if len(valid_y_train) > 0 else 0
        print(f"\n{'='*70}")
        print(f"TRAINING DATA CLASS DISTRIBUTION:")
        print(f"  Positive examples: {pos_count:,} ({pos_ratio*100:.2f}%)")
        print(f"  Negative examples: {neg_count:,} ({(1-pos_ratio)*100:.2f}%)")
        print(f"  Total valid: {len(valid_y_train):,}")
        if pos_ratio < 0.1:
            print(f"  ⚠️  WARNING: Severe class imbalance detected!")
            print(f"  Using Focal Loss to handle imbalance automatically")
        print(f"{'='*70}\n")
               
        end_preproc = datetime.now()
        
        preproc_time_min = int((end_preproc-time_start).total_seconds() / 60) % 60
        
        time_start = datetime.now()
        
        cm = CyclingModel(X_decoder_num_ls=X_decoder_num_train,
                     y_decoder_ls=y_decoder_train,
                     X_encoder_num_ls=X_encoder_num_train,
                     X_profile_decoder_ls=X_profile_decoder_train,
                     X_finish_decoder_ls=X_finish_decoder_train,
                     X_profile_encoder_ls=X_profile_encoder_train,
                     X_finish_encoder_ls=X_finish_encoder_train,
                     y_img_encoder_ls=y_img_encoder_train,
                     initial_bias=initial_bias,
                     encoder_dropout=encoder_dropout,
                     encoder_regularizer=encoder_regularizer,
                     decoder_dropout=decoder_dropout,
                     decoder_regularizer=decoder_regularizer,
                     activation=activation,
                     lstm_units=lstm_units,
                     use_skip_connection=use_skip_connection)
        
        cm.fetch_pretrained_model(train=True)
        cm.model = cm.build_model()
        print(cm.model.summary())
        cm.compile_model(precision_treshold, adam_beta_1, adam_beta_2, use_focal_loss=use_focal_loss)
        
        # Load Stage 1 weights if requested (Stage 2 training)
        if load_stage1_model:
            stage1_weights_path = f'{stage1_model_path}/stage1_weights.h5'
            if os.path.exists(stage1_weights_path):
                print(f"\n{'='*70}")
                print(f"✅ LOADING STAGE 1 WEIGHTS FROM: {stage1_weights_path}")
                cm.model.load_weights(stage1_weights_path)
                print(f"{'='*70}\n")
            else:
                print(f"\n{'='*70}")
                print(f"⚠️  WARNING: Stage 1 weights not found at {stage1_weights_path}")
                print(f"Proceeding with random initialization")
                print(f"{'='*70}\n")
        
        # Calculate position-based sample weights
        # Position 1 → weight 26, Position 25 → weight 2, Position 26+ → weight 1, Masked → weight 0
        sample_weights = None
        if use_class_weights and not use_stratified_batching:
            y_np = np.array(y_decoder_train).astype(np.float64)
            pos_np = np.array(result_positions_train).astype(np.float64).squeeze()

            # Position weight: max(27 - position, 1) for positives, 1 for negatives
            position_weights = np.clip(27 - pos_np, 1, 26)
            # Only apply position weights to positives (y=1), negatives get weight 1
            sample_weights = np.where(y_np.squeeze() == 1, position_weights, 1.0)
            # Mask out padded positions
            sample_weights = np.where(np.abs(y_np.squeeze() - MASK_VALUE) < 1.0, 0.0, sample_weights)

            # Stats
            valid_mask = np.abs(y_np.squeeze() - MASK_VALUE) > 1.0
            pos_weights = sample_weights[valid_mask & (y_np.squeeze() == 1)]
            print(f"\n{'='*70}")
            print(f"USING POSITION-BASED SAMPLE WEIGHTS:")
            print(f"  Position 1 → weight 26, Position 25 → weight 2, Negative → weight 1")
            print(f"  Positive weights range: {pos_weights.min():.0f} - {pos_weights.max():.0f}")
            print(f"  Mean positive weight: {pos_weights.mean():.1f}")
            print(f"  Masked positions: {(~valid_mask).sum()}")
            print(f"{'='*70}\n")
        
        # Setup stratified batching (guarantees positives in every batch)
        train_generator = None
        val_generator = None
        if use_stratified_batching:
            from cycling_manager.training_utils import StratifiedBatchGenerator
            
            # Determine minimum positives per batch based on stage
            min_positives = 2 if create_balanced_subset else 1
            
            print(f"\n{'='*70}")
            print(f"USING STRATIFIED BATCHING:")
            print(f"  Minimum positives per batch: {min_positives}")
            print(f"  Batch size: {batchsize}")
            print(f"{'='*70}\n")
            
            # Create training generator
            X_train_list = [X_encoder_num_train, X_profile_encoder_train, X_finish_encoder_train,
                           X_decoder_num_train, X_profile_decoder_train, X_finish_decoder_train]
            train_generator = StratifiedBatchGenerator(
                X_train_list, y_decoder_train,
                batch_size=batchsize,
                min_positives_per_batch=min_positives,
                shuffle=shuffle
            )
            
            # Create validation generator
            X_val_list = [X_encoder_num_val, X_profile_encoder_val, X_finish_encoder_val,
                         X_decoder_num_val, X_profile_decoder_val, X_finish_decoder_val]
            val_generator = StratifiedBatchGenerator(
                X_val_list, y_decoder_val,
                batch_size=batchsize,
                min_positives_per_batch=1,
                shuffle=False
            )
        
        # Setup warmup learning rate schedule
        lr_callback = None
        if use_warmup_lr:
            from tensorflow.keras.callbacks import LearningRateScheduler
            
            print(f"\n{'='*70}")
            print(f"USING WARMUP LEARNING RATE SCHEDULE:")
            print(f"  Warmup: 0.0001 → 0.001 (epochs 0-3)")
            print(f"  Peak: 0.001 (epochs 3-10)")
            print(f"  Decay: 0.001 → 0.0001 (epochs 10+)")
            print(f"{'='*70}\n")
            
            lr_schedule = cm.create_warmup_lr_schedule(
                initial_lr=0.0001,
                warmup_epochs=3,
                peak_lr=0.001,
                decay_start=10,
                min_lr=0.0001
            )
            lr_callback = LearningRateScheduler(lr_schedule, verbose=1)
        
        # Train the model
        if use_stratified_batching:
            # Use generators
            model, history = cm.train_model(
                validation_data=val_generator,
                shuffle=shuffle,
                timestamp=timestamp,
                tensorboard=tensorboard,
                batch_size=batchsize,
                es_monitor=es_monitor,
                es_patience=es_patience,
                lr_patience=lr_patience,
                train_generator=train_generator,
                lr_callback=lr_callback,
                epochs=epochs
            )
        else:
            # Use standard fit with optional sample weights
            model, history = cm.train_model(
                validation_data=([X_encoder_num_val, X_profile_encoder_val, X_finish_encoder_val,
                                 X_decoder_num_val, X_profile_decoder_val, X_finish_decoder_val], y_decoder_val),
                shuffle=shuffle,
                timestamp=timestamp,
                tensorboard=tensorboard,
                batch_size=batchsize,
                es_monitor=es_monitor,
                es_patience=es_patience,
                lr_patience=lr_patience,
                sample_weights=sample_weights,
                lr_callback=lr_callback,
                epochs=epochs
            )
        
        # Save Stage 1 model if requested
        if save_stage1_model:
            os.makedirs(stage1_model_path, exist_ok=True)
            stage1_weights_path = f'{stage1_model_path}/stage1_weights.h5'
            
            # Get best validation recall
            val_index = history.history['val_loss'].index(min(history.history['val_loss']))
            best_val_recall = history.history['val_recall'][val_index]
            
            print(f"\n{'='*70}")
            print(f"💾 SAVING STAGE 1 MODEL TO: {stage1_weights_path}")
            print(f"  Best validation recall: {best_val_recall:.4f}")
            cm.model.save_weights(stage1_weights_path)
            
            # Save metadata
            import json
            metadata = {
                'epochs': len(history.history['loss']),
                'best_val_recall': float(best_val_recall),
                'best_val_loss': float(min(history.history['val_loss'])),
                'timestamp': timestamp
            }
            with open(f'{stage1_model_path}/config.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"✅ Stage 1 model saved successfully!")
            print(f"{'='*70}\n")
        
        
        end_model = datetime.now()
        
        model_time_min = int((end_model-time_start).total_seconds() / 60) % 60
        
        val_loss = min(history.history['val_loss'])
        val_index = history.history['val_loss'].index(val_loss)
        
        val_precision = history.history['val_precision'][val_index]
        val_recall = history.history['val_recall'][val_index]
        train_loss = history.history['loss'][val_index]
        train_recall = history.history['recall'][val_index]
        train_precision = history.history['precision'][val_index]
        
        params = dict(
                # Model parameters
                context='train',
                model_type=model_type,
                seq_set_start=start,
                seq_set_end=end,
                seq_val_set_size = val[['year', 'race_name']].drop_duplicates().values,
                seq_maxlen_num = maxlen_num,
                seq_maxlen_img = maxlen_img,
                seq_img = img,
                seq_binary = binary,
                best_treshold = cm.threshold_finder.best_threshold,
                initial_bias = cm.initial_bias,
                seq_y_encoder = y_encoder,
                seq_num_cap = num_cap,
                seq_img_cap = img_cap,
                seq_extra = 'increased model capacity',
                seq_moving_average = moving_average_dict,
                encoder_resnet = resnet,
                encoder_num_shape=X_encoder_num_train.shape,
                encoder_profile_shape=X_profile_encoder_train.shape,
                encoder_finish_shape=X_finish_encoder_train.shape,
                encoder_dropout= encoder_dropout,
                encoder_regularizer = encoder_regularizer,
                decoder_dropout = decoder_dropout,
                decoder_regularizer = decoder_regularizer,
                decoder_num_shape=X_decoder_num_train.shape,
                decoder_profile_shape=X_profile_decoder_train.shape,
                decoder_finish_shape=X_finish_decoder_train.shape,
                hyper_batch_size=batchsize,
                hyper_lr_patience=lr_patience,
                hyper_es_patience=es_patience,
                hyper_states=states,
                hyper_precision_treshold = precision_treshold,
                hyper_shuffle = shuffle,
                hyper_activation= activation,
                hyper_adam_beta_1 = adam_beta_1, 
                hyper_adam_beta_2 = adam_beta_2,
                time_preproc_min=preproc_time_min,
                time_model_min=model_time_min,
                use_focal_loss=use_focal_loss,
                use_class_weights=use_class_weights,
                git_commit=_get_git_commit(),
                )
            
        metrics = dict(
                train_loss=train_loss,
                train_precision=train_precision,
                train_recall=train_recall,
                val_loss=val_loss,
                val_precision=val_precision,
                val_recall=val_recall,
            )
        
        try:
            save_model(cm.model, params=params, metrics=metrics)
        except:
            print(stylize(f"cloud saving failed for model  {timestamp}", colored.fg("red")))
            pass
        
        pad_value = 21

        if y_decoder_test.shape[1] < pad_value:
                X_decoder_num_test = tf.keras.utils.pad_sequences(X_decoder_num_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
                X_profile_decoder_test = tf.keras.utils.pad_sequences(X_profile_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
                X_finish_decoder_test = tf.keras.utils.pad_sequences(X_finish_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)
                y_decoder_test = tf.keras.utils.pad_sequences(y_decoder_test, maxlen=pad_value, padding='post', value=MASK_VALUE)

        eval = cm.evaluate_with_threshold([X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test, X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test], y_decoder_test)
        
        eval_params = dict(
            #context = 'test',
            encoder_num_shape=X_encoder_num_test.shape,
            encoder_profile_shape=X_profile_encoder_test.shape,
            encoder_finish_shape=X_finish_encoder_test.shape,
            decoder_num_shape=X_decoder_num_test.shape,
            decoder_profile_shape=X_profile_decoder_test.shape,
            decoder_finish_shape=X_finish_decoder_test.shape,
            val_set_size = test[['year', 'race_name']].drop_duplicates().values
        )
        
        eval_metrics = dict(
            test_recall = eval['recall'],
            test_precision = eval['precision'],
           # test_confusion = eval['confusion_matrix'],
            test_roc_auc = eval['roc_auc']
        )
        
        #save_model(metrics = eval_metrics, params= eval_params)
        ###
        preds, preds_proba = cm.predict_with_threshold([X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test, X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test], cm.threshold_finder.best_threshold)
        
        # Squeeze last dimension for binary classification (shape: (batch, 21, 1) -> (batch, 21))
        if preds.ndim == 3 and preds.shape[-1] == 1:
            preds = preds[:, :, 0]
        if preds_proba.ndim == 3 and preds_proba.shape[-1] == 1:
            preds_proba = preds_proba[:, :, 0]
        
        # DEBUG: Drop into debugger after predictions are ready
        print(f"\n=== Predictions generated successfully ===")
        print(f"Preds shape: {preds.shape}, dtype: {preds.dtype}")
        print(f"Preds_proba shape: {preds_proba.shape}, dtype: {preds_proba.dtype}")
        print(f"y_decoder_test shape: {y_decoder_test.shape}, dtype: {y_decoder_test.dtype}")
        # Calculate confusion matrix on filtered (non-masked) values
        from sklearn.metrics import confusion_matrix, precision_recall_curve
        import json
        import tempfile
        
        # Flatten both predictions and labels first
        preds_flat = np.array(preds).flatten()
        y_test_flat = np.array(y_decoder_test).flatten().astype(np.float64)
        preds_proba_flat = np.array(preds_proba).flatten()

        # Create mask on flattened arrays (tolerance-based + binary filter)
        mask = np.abs(y_test_flat - MASK_VALUE) > 1.0
        binary_mask = np.isin(y_test_flat[mask], [0.0, 1.0])

        y_true_filtered = y_test_flat[mask][binary_mask]
        preds_filtered = preds_flat[mask][binary_mask]
        preds_proba_filtered = preds_proba_flat[mask][binary_mask]

        test_confusion_matrix = confusion_matrix(y_true_filtered, preds_filtered)
        print(f"\n=== Test Set Confusion Matrix ===")
        print(test_confusion_matrix)
        print(f"True Negatives: {test_confusion_matrix[0,0]}, False Positives: {test_confusion_matrix[0,1]}")
        print(f"False Negatives: {test_confusion_matrix[1,0]}, True Positives: {test_confusion_matrix[1,1]}")
        
        # Calculate precision-recall curve
        precisions, recalls, thresholds = precision_recall_curve(y_true_filtered, preds_proba_filtered)
        
        # Save PR curve to MLflow as JSON artifact
        pr_curve_data = {
            "precisions": precisions.tolist(),
            "recalls": recalls.tolist(),
            "thresholds": thresholds.tolist()
        }
        
        # Create temporary file for PR curve
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(pr_curve_data, f, indent=2)
            pr_curve_path = f.name
        
        # Log to MLflow
        try:
            import mlflow
            mlflow.log_artifact(pr_curve_path, "precision_recall_curve")
            print(f"\n=== Precision-Recall Curve saved to MLflow ===")
            print(f"Points in curve: {len(precisions)}")
        except Exception as e:
            print(f"Warning: Could not save PR curve to MLflow: {e}")
        finally:
            # Clean up temp file
            if os.path.exists(pr_curve_path):
                os.remove(pr_curve_path)
        
        path = f'models/full_model/{timestamp}'
        complete_model_path = f'{path}_complete'

            # Create directories
        os.makedirs(path, exist_ok=True)
        os.makedirs(complete_model_path, exist_ok=True)
        
        # Save the model using weights-only method to avoid shared object issues
        print("Saving model weights and configuration...")
        cm.save_model_weights_only(complete_model_path)

        # Also save the old format for compatibility (with error handling)
        try:
            print("Saving legacy model format...")
            model.save(path)
        except Exception as e:
            print(f"Warning: Could not save full model: {e}")
            print("Saving weights as fallback...")
            model.save_weights(f"{path}/model_weights_legacy.h5")
        
        # Also save the old format for compatibility
        #model.save(path)
        
        print(f"\n=== TEST SET PREDICTIONS ===")
        print(f"Races in test set: {test[['year', 'race_name']].drop_duplicates().values}")
        get_top_riders(preds, preds_proba, test, y_img_encoder_test, path, pred_topn, pred_mask)

        predict_params = dict(
            context='test/predict',
            pred_mask=pred_mask
        )
        
        predict_params.update(eval_params)
        
        #### CSV PREDICTION (Future Race) ####
        try:
            print(stylize("Starting CSV-based prediction...", colored.fg("blue")))
            merged_pred = get_data()
            preprocessed_pred = preprocess(merged_pred, pred=True)
            df_train_giro, df_val_giro, df_giro = split(preprocessed_pred, 2025, 2023)

            max_year = df_giro['year'].max()
            df_giro = df_giro[df_giro['year'] == max_year].copy()
            print(f"CSV prediction: {df_giro[['year', 'race_name']].drop_duplicates().values}")

            X_decoder_num_giro, y_decoder_giro, X_encoder_num_giro, X_profile_decoder_giro, X_finish_decoder_giro, X_profile_encoder_giro, X_finish_encoder_giro, y_img_encoder_giro = \
                get_seq(preprocessed_pred, df_giro, maxlen_num=maxlen_num, maxlen_img=maxlen_img, img=img, binary=binary, y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap, resnet=resnet)

            preds_giro, preds_giro_proba = cm.predict_with_threshold([
                X_encoder_num_giro, X_profile_encoder_giro, X_finish_encoder_giro,
                X_decoder_num_giro, X_profile_decoder_giro, X_finish_decoder_giro
            ])

            get_top_riders(preds_giro, preds_giro_proba, df_giro, y_img_encoder_giro, path, pred_topn, pred_mask)
            predict_params.update({'context': 'csv_prediction', 'pred_mask': pred_mask})
        except Exception as e:
            print(stylize(f"CSV prediction failed: {e} — skipping (not critical)", colored.fg("yellow")))

# Plot model architecture
        try:
            plot_model(cm.model, to_file=f'{path}/model_architecture.png', show_shapes=True)
            print("Model architecture plot saved")
        except Exception as e:
            print(f"Warning: Could not save model plot: {e}")

        # Final save with artifacts
        try:
            save_model(artifacts=path, params=predict_params, metrics=eval_metrics)
        except Exception as e:
            print(f"Warning: Could not save to registry: {e}")
                
        print(stylize(f"Training and Giro prediction completed successfully! Models saved to {path}", colored.fg("green")))
        
        # Return sequences for Stage 2 reuse if this is Stage 1
        if save_stage1_model:
            sequences_dict = {
                # Training sequences (ORIGINAL, not balanced)
                'X_decoder_num_train': original_sequences['X_decoder_num_train'],
                'y_decoder_train': original_sequences['y_decoder_train'],
                'X_encoder_num_train': original_sequences['X_encoder_num_train'],
                'X_profile_decoder_train': original_sequences['X_profile_decoder_train'],
                'X_finish_decoder_train': original_sequences['X_finish_decoder_train'],
                'X_profile_encoder_train': original_sequences['X_profile_encoder_train'],
                'X_finish_encoder_train': original_sequences['X_finish_encoder_train'],
                'y_img_encoder_train': original_sequences['y_img_encoder_train'],
                # Validation sequences
                'X_decoder_num_val': X_decoder_num_val,
                'y_decoder_val': y_decoder_val,
                'X_encoder_num_val': X_encoder_num_val,
                'X_profile_decoder_val': X_profile_decoder_val,
                'X_finish_decoder_val': X_finish_decoder_val,
                'X_profile_encoder_val': X_profile_encoder_val,
                'X_finish_encoder_val': X_finish_encoder_val,
                'y_img_encoder_val': y_img_encoder_val,
                # Test sequences
                'X_decoder_num_test': X_decoder_num_test,
                'y_decoder_test': y_decoder_test,
                'X_encoder_num_test': X_encoder_num_test,
                'X_profile_decoder_test': X_profile_decoder_test,
                'X_finish_decoder_test': X_finish_decoder_test,
                'X_profile_encoder_test': X_profile_encoder_test,
                'X_finish_encoder_test': X_finish_encoder_test,
                'y_img_encoder_test': y_img_encoder_test,
                # Biases
                'initial_bias': initial_bias,
                'val_bias': val_bias,
                'test_bias': test_bias,
                # Dataframes for metadata
                'train_df': train,
                'val_df': val,
                'test_df': test
            }
            return sequences_dict
        
        return None


if __name__ == '__main__':
    
    times = 2
    
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    for i in range(0,times):
            # elu alpha
        activation = random.choice(['elu', 'relu'])
        beta_1 = random.uniform(0.90, 0.92)
        beta_2 = random.uniform(0.975, 0.99)
        maxlen_num = random.choice([15, 20])
        maxlen_img = maxlen_num
        
        shuffle =   random.choice([True])
        states =   random.choice([False])
        batchsize =   random.choice([16,32])
    
        precision_treshold = random.choice([0.08])
        
        #moving_average_val = random.choice([15, 20, 25, 30, 35, 40])
        
        encoder_dropout = random.uniform(0.3, 0.42)
        
        encoder_regularizer= random.uniform(0.3, 0.42)
        
        decoder_dropout = random.uniform(0.25, 0.32)
        
        decoder_regularizer= random.uniform(0.25, 0.34)
        
        random_choice = random.choice([10, 20, 30])
        
        moving_average_dict= {1.0:random_choice,
                              2.0:random_choice,
                              3.0:random_choice,
                              4.0:random_choice,
                              5.0:random_choice}
        
        
        # moving_average_dict= {1.0:random.choice([10, 20, 30, 40]),
        #                       2.0:random.choice([10, 20, 30, 40]),
        #                       3.0:random.choice([10, 20, 30, 40]),
        #                       4.0:random.choice([10, 20, 30, 40]),
        #                       5.0:random.choice([10, 20, 30, 40])}
        
        #print(stylize(f"started run for {activation, beta_1, beta_2, maxlen_img, shuffle, states, batchsize, precision_treshold, moving_average_val} at {timestamp}", colored.fg("blue")))

        # decoder_dropout = 0.11
        # decoder_regularizer = 0.11
        # encoder_regularizer	= 0.15
        # encoder_dropout = 0.11
        # beta_1 = 0.96
        # beta_2 = 0.91
        # batchsize = 16
        # precision_treshold = 0.3
        # shuffle = False
        # states = True
        # maxlen_img = 25
        # maxlen_num = maxlen_img
        # moving_average_dict= {1.0:40, 2.0:40, 3.0:30, 4.0:20, 5.0:10}
        # activation = 'elu'
        
        
        try:
            train(
            end = 2025,
            start = 2020,
            maxlen_num = maxlen_num,
            maxlen_img = maxlen_img,
            img = True,
            binary = 'binary',
            y_encoder = False,
            num_cap = 999,
            img_cap = 999,
            resnet = False,
            tensorboard = True,
            states = states,
            precision_treshold = precision_treshold, #added 0.9 for test set
            batchsize = batchsize,
            lr_patience = 2,
            lr_monitor = 'val_loss',
            es_patience = 5,
            es_monitor = 'val_loss',
            encoder_dropout =encoder_dropout,
            encoder_regularizer = encoder_regularizer,
            decoder_dropout = decoder_dropout,
            decoder_regularizer = decoder_regularizer,
            pred_mask = 3,
            pred_topn = 50,
            shuffle=shuffle, #try to change
            activation=activation, 
            adam_beta_1 = beta_1, 
            adam_beta_2 =beta_2,
            model_type = os.environ.get('MODEL_TYPE'),
            moving_average_dict = moving_average_dict
            )

        except Exception as e:
            import traceback
            print(activation, beta_1, beta_2)
            print(e)
            traceback.print_exc()
        