"""
Modern Cycling Model Training Script
====================================

Integrates transformer architecture with existing preprocessing pipeline
"""

import os
import time
import random
import numpy as np
import pandas as pd
from datetime import datetime
from colorama import Fore, Style
import colored
from colored import stylize

# Your existing imports
from cycling_manager.sequence.sequences_image_encoder import get_full_sequence
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.registry_2 import save_model
from cycling_manager.utils import get_top_riders

# New imports for modern architecture
from cycling_manager.models.modern_cycling_model import ModernCyclingModel
from cycling_manager.models.modern_utils import (
    get_modern_metrics, 
    create_modern_callbacks,
    diagnose_prediction_diversity,
    save_model_modern
)

# Enable eager execution for debugging

import os
import warnings
import tensorflow as tf

# Method 1: Set environment variable to disable GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DISABLE_MPS"] = "1"  # Specifically for Mac Metal

# Method 2: Explicitly disable all GPU devices through TensorFlow API
physical_devices = tf.config.list_physical_devices('GPU')
if len(physical_devices) > 0:
    tf.config.set_visible_devices([], 'GPU')

print("GPU devices available:", tf.config.list_physical_devices('GPU'))

tf.config.run_functions_eagerly(True)


def preproc(end: int, start: int):
    """
    Get data, preprocess and split into train/val/test
    
    Args:
        start: start year
        end: last year to take into account
    
    Returns:
        tuple: (df, train, val, test)
    """
    print(stylize("📊 Starting data preprocessing...", colored.fg("blue")))
    
    df = preprocess(get_data(local=False))
    train, val, test = split(df, end, start)
    
    print(f"✅ Data split completed:")
    print(f"   - Training samples: {len(train)}")
    print(f"   - Validation samples: {len(val)}")
    print(f"   - Test samples: {len(test)}")
    
    return df, train, val, test

def get_seq(df, subset, maxlen_num=30, maxlen_img=30, img=True, binary='binary', 
            y_encoder=False, num_cap=999, img_cap=999, resnet=False):
    """
    Get sequences for train/val/test with improved logging
    
    Args:
        df: full df to extract data from
        subset: df of rider/year/tour
        maxlen_num: maximum length numerical features
        maxlen_img: maximum length image features
        img: include or exclude images
        binary: binary classification type
        y_encoder: True if include result in encoder
        num_cap: include races based on finishing position
        img_cap: include img based on finishing position
        resnet: to use pretrained resnet as img processor
    
    Returns:
        tuple: All sequence data
    """
    print(f"🔄 Generating sequences for {len(subset)} samples...")
    
    sequences = get_full_sequence(
        df, subset, 
        maxlen_num=maxlen_num, 
        maxlen_img=maxlen_img, 
        img=img, 
        binary=binary, 
        y_encoder=y_encoder, 
        num_cap=num_cap, 
        img_cap=img_cap,
        resnet=resnet
    )
    
    # Log sequence shapes
    X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls = sequences
    
    print(f"✅ Sequences generated:")
    print(f"   - Decoder numerical: {X_decoder_num_ls.shape}")
    print(f"   - Encoder numerical: {X_encoder_num_ls.shape}")
    print(f"   - Target shape: {y_decoder_ls.shape}")
    
    return sequences

def get_bias(y_decoder, verbose=True):
    """
    Calculate bias for imbalanced classes, accounting for masked values
    
    Args:
        y_decoder: Target array with potential masked values (-1000.0)
        verbose: Whether to print bias information
    
    Returns:
        tf.keras.initializers.Constant: Bias initializer
    """
    # Get counts but exclude the masked values (-1000.0)
    mask = y_decoder != -1000.0
    valid_y = y_decoder[mask]
    
    unique_values, counts = np.unique(valid_y, return_counts=True)
    
    # Calculate class distribution
    if len(unique_values) >= 2:
        zero_count = counts[unique_values == 0][0] if 0 in unique_values else 1
        one_count = counts[unique_values == 1][0] if 1 in unique_values else 1
        
        # Calculate bias
        bias = np.log(one_count / zero_count)
        
        if verbose:
            print(f"📊 Class distribution:")
            print(f"   - Negative class (0): {zero_count:,} samples ({zero_count/len(valid_y)*100:.1f}%)")
            print(f"   - Positive class (1): {one_count:,} samples ({one_count/len(valid_y)*100:.1f}%)")
            print(f"   - Calculated bias: {bias:.4f}")
    else:
        bias = 0.0
        if verbose:
            print("⚠️  Warning: Only one class found, using zero bias")
    
    return tf.keras.initializers.Constant(bias)

def create_modern_model(sequences_train, model_config):
    """
    Create and compile modern transformer model
    
    Args:
        sequences_train: Training sequences
        model_config: Model configuration dict
    
    Returns:
        ModernCyclingModel: Compiled model
    """
    print(stylize("🏗️  Building modern transformer model...", colored.fg("yellow")))
    
    # Unpack sequences
    (X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, 
     X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls) = sequences_train
    
    # Calculate initial bias
    initial_bias = get_bias(y_decoder_ls)
    
    # Create model
    model = ModernCyclingModel(
        d_model=model_config.get('d_model', 128),
        num_heads=model_config.get('num_heads', 8),
        num_layers=model_config.get('num_layers', 4),
        dff=model_config.get('dff', 512),
        dropout_rate=model_config.get('dropout_rate', 0.1),
        initial_bias=initial_bias,
        use_diversity_loss=model_config.get('use_diversity_loss', True),
        diversity_weight=model_config.get('diversity_weight', 0.01)
    )
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=model_config.get('learning_rate', 1e-4),
            #weight_decay=model_config.get('weight_decay', 1e-4),
            beta_1=model_config.get('adam_beta_1', 0.9),
            beta_2=model_config.get('adam_beta_2', 0.999)
        ),
        loss=model_config.get('loss_function', 'masked_focal_loss'),
        metrics=get_modern_metrics(model_config.get('thresholds', [0.1, 0.2, 0.3, 0.4, 0.5]))
    )
    
    print("✅ Model compiled successfully")
    return model

def train_modern_model(model, sequences_train, sequences_val, training_config, timestamp):
    """
    Train the modern model with advanced callbacks
    
    Args:
        model: Compiled model
        sequences_train: Training sequences
        sequences_val: Validation sequences
        training_config: Training configuration
        timestamp: Timestamp for saving
    
    Returns:
        tuple: (model, history)
    """
    print(stylize("🚀 Starting model training...", colored.fg("green")))
    
    tf.keras.backend.clear_session()
    import gc
    gc.collect()
    
    time_start = datetime.now()
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    # Unpack sequences
    (X_decoder_num_train, y_decoder_train, X_encoder_num_train, X_profile_decoder_train, 
     X_finish_decoder_train, X_profile_encoder_train, X_finish_encoder_train, y_img_encoder_train) = sequences_train
    
    (X_decoder_num_val, y_decoder_val, X_encoder_num_val, X_profile_decoder_val, 
     X_finish_decoder_val, X_profile_encoder_val, X_finish_encoder_val, y_img_encoder_val) = sequences_val
    
    # Prepare training data
    X_train = [X_encoder_num_train, X_profile_encoder_train, X_finish_encoder_train,
               X_decoder_num_train, X_profile_decoder_train, X_finish_decoder_train]
    
    X_val = [X_encoder_num_val, X_profile_encoder_val, X_finish_encoder_val,
             X_decoder_num_val, X_profile_decoder_val, X_finish_decoder_val]
    
    # Create callbacks
    callbacks = create_modern_callbacks(
        timestamp=timestamp,
        monitor=training_config.get('monitor', 'val_auc'),
        patience=training_config.get('patience', 15),
        lr_patience=training_config.get('lr_patience', 7),
        min_lr=training_config.get('min_lr', 1e-6),
        tensorboard=training_config.get('tensorboard', True)
    )
    
    # Train model
    history = model.fit(
        X_train, y_decoder_train,
        validation_data=(X_val, y_decoder_val),
        epochs=training_config.get('epochs', 100),
        batch_size=training_config.get('batch_size', 32),
        callbacks=callbacks,
        shuffle=training_config.get('shuffle', True),
        verbose=1
    )
    
    print("✅ Training completed successfully")
    return model, history

def evaluate_modern_model(model, sequences_test, test_df, timestamp):
    """
    Comprehensive evaluation of the modern model
    
    Args:
        model: Trained model
        sequences_test: Test sequences
        test_df: Test dataframe
        timestamp: Timestamp for saving
    
    Returns:
        dict: Evaluation metrics
    """
    print(stylize("📈 Evaluating model performance...", colored.fg("cyan")))
    
    # Unpack sequences
    (X_decoder_num_test, y_decoder_test, X_encoder_num_test, X_profile_decoder_test, 
     X_finish_decoder_test, X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test) = sequences_test
    
    # Prepare test data
    X_test = [X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test,
              X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test]
    
    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    
    # Diagnose prediction diversity
    diversity_metrics = diagnose_prediction_diversity(y_pred_proba, y_decoder_test)
    
    # Standard evaluation metrics
    eval_metrics = model.evaluate(X_test, y_decoder_test, verbose=0)
    metric_names = model.metrics_names
    
    # Create evaluation dictionary
    evaluation = {
        'diversity_metrics': diversity_metrics,
        'model_metrics': dict(zip(metric_names, eval_metrics))
    }
    
    # Log results
    print("📊 Evaluation Results:")
    print(f"   - Prediction variance: {diversity_metrics['prediction_variance']:.6f}")
    print(f"   - Unique predictions: {diversity_metrics['unique_predictions']}")
    print(f"   - Discrimination gap: {diversity_metrics['discrimination_gap']:.4f}")
    
    for metric_name, value in evaluation['model_metrics'].items():
        if isinstance(value, float):
            print(f"   - {metric_name}: {value:.4f}")
    
    # Generate top riders predictions
    thresholds = [0.2, 0.3, 0.25]
    best_threshold = find_best_threshold(y_decoder_test, y_pred_proba, thresholds)
    
    y_pred_binary = (y_pred_proba > best_threshold).astype(int)
    
    # Save predictions
    path = f'models/modern_model/{timestamp}'
    os.makedirs(path, exist_ok=True)
    
    get_top_riders(y_pred_binary, y_pred_proba, test_df, y_img_encoder_test, path, 
                   topn=20, pred_mask=3)
    
    evaluation['best_threshold'] = best_threshold
    evaluation['predictions_path'] = path
    
    return evaluation

def find_best_threshold(y_true, y_pred_proba, thresholds):
    """
    Find the best threshold based on F1 score
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        thresholds: List of thresholds to test
    
    Returns:
        float: Best threshold
    """
    from sklearn.metrics import f1_score
    
    # Remove masked values
    mask = y_true != -1000.0
    y_true_valid = y_true[mask]#.flatten()
    y_pred_valid = y_pred_proba[mask]#.flatten()
    
    best_threshold = 0.5
    best_f1 = 0
    
    for threshold in thresholds:
        y_pred_binary = (y_pred_valid > threshold).astype(int)
        f1 = f1_score(y_true_valid, y_pred_binary, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"🎯 Best threshold: {best_threshold:.3f} (F1: {best_f1:.4f})")
    return best_threshold

def predict_tour(model, timestamp, preprocess_config):
    """
    Make predictions for upcoming tour
    
    Args:
        model: Trained model
        timestamp: Timestamp for saving
        preprocess_config: Preprocessing configuration
    
    Returns:
        None
    """
    print(stylize("🚴 Making Tour predictions...", colored.fg("magenta")))
    
    # Prepare Tour data
    merged_pred = get_data()
    preprocessed_pred = preprocess(merged_pred, pred=True)
    df_train_tour, df_val_tour, df_tour = split(preprocessed_pred, 2025, 2023)
    
    # Get Tour sequences
    sequences_tour = get_seq(
        preprocessed_pred, df_tour, 
        maxlen_num=preprocess_config['maxlen_num'],
        maxlen_img=preprocess_config['maxlen_img'],
        img=preprocess_config['img'],
        binary=preprocess_config['binary'],
        y_encoder=preprocess_config['y_encoder'],
        num_cap=preprocess_config['num_cap'],
        img_cap=preprocess_config['img_cap'],
        resnet=preprocess_config['resnet']
    )
    
    # Unpack sequences
    (X_decoder_num_tour, y_decoder_tour, X_encoder_num_tour, X_profile_decoder_tour, 
     X_finish_decoder_tour, X_profile_encoder_tour, X_finish_encoder_tour, y_img_encoder_tour) = sequences_tour
    
    # Prepare prediction data
    X_tour = [X_encoder_num_tour, X_profile_encoder_tour, X_finish_encoder_tour,
              X_decoder_num_tour, X_profile_decoder_tour, X_finish_decoder_tour]
    
    # Make predictions
    preds_tour_proba = model.predict(X_tour, verbose=0)
    
    # Convert to binary predictions (using a reasonable threshold)
    preds_tour_binary = (preds_tour_proba > 0.3).astype(int)
    
    # Save Tour predictions
    path = f'models/modern_model/{timestamp}'
    get_top_riders(preds_tour_binary, preds_tour_proba, df_tour, y_img_encoder_tour, 
                   path, topn=25, pred_mask=3)
    
    print("✅ Tour predictions completed")

def train(end=2025, start=2020, **kwargs):
    """
    Main training function with modern architecture
    
    Args:
        end: End year for training data
        start: Start year for training data
        **kwargs: Additional configuration parameters
    
    Returns:
        None
    """
    time_start = datetime.now()
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    print(stylize(f"🏁 Starting training run {timestamp}", colored.fg("blue")))
    print(f"📅 Training period: {start} - {end}")
    
    # Configuration
    preprocess_config = {
        'maxlen_num': kwargs.get('maxlen_num', 20),
        'maxlen_img': kwargs.get('maxlen_img', 20),
        'img': kwargs.get('img', True),
        'binary': kwargs.get('binary', 'binary'),
        'y_encoder': kwargs.get('y_encoder', False),
        'num_cap': kwargs.get('num_cap', 999),
        'img_cap': kwargs.get('img_cap', 999),
        'resnet': kwargs.get('resnet', False)
    }
    
    model_config = {
        'd_model': kwargs.get('d_model', 128),
        'num_heads': kwargs.get('num_heads', 8),
        'num_layers': kwargs.get('num_layers', 4),
        'dff': kwargs.get('dff', 512),
        'dropout_rate': kwargs.get('dropout_rate', 0.1),
        'learning_rate': kwargs.get('learning_rate', 1e-4),
        'weight_decay': kwargs.get('weight_decay', 1e-4),
        'adam_beta_1': kwargs.get('adam_beta_1', 0.9),
        'adam_beta_2': kwargs.get('adam_beta_2', 0.999),
        'use_diversity_loss': kwargs.get('use_diversity_loss', True),
        'diversity_weight': kwargs.get('diversity_weight', 0.01)
    }
    
    training_config = {
        'epochs': kwargs.get('epochs', 100),
        'batch_size': kwargs.get('batch_size', 32),
        'patience': kwargs.get('patience', 15),
        'lr_patience': kwargs.get('lr_patience', 7),
        'min_lr': kwargs.get('min_lr', 1e-6),
        'monitor': kwargs.get('monitor', 'val_auc'),
        'tensorboard': kwargs.get('tensorboard', True),
        'shuffle': kwargs.get('shuffle', True)
    }
    
    try:
        # 1. Data preprocessing
        df, train_df, val_df, test_df = preproc(end, start)
        
        #train_df = train_df.sample(50)
        #test_df = test_df.sample(20)
        #val_df = val_df.sample(20)

        # 2. Generate sequences
        sequences_train = get_seq(df, train_df, **preprocess_config)
        sequences_val = get_seq(df, val_df, **preprocess_config)
        sequences_test = get_seq(df, test_df, **preprocess_config)
        
        # 3. Create and compile model
        #model = create_modern_model(sequences_train, model_config)
        from cycling_manager.models.modern_cycling_model import integrate_with_existing_pipeline

        model = integrate_with_existing_pipeline(sequences_train, sequences_val, **model_config)
        
        # 4. Train model
        model, history = train_modern_model(model, sequences_train, sequences_val, 
                                           training_config, timestamp)
        
        # 5. Evaluate model
        evaluation = evaluate_modern_model(model, sequences_test, test_df, timestamp)
        
        # 6. Save model
        save_model_modern(model, timestamp, {
            'preprocess_config': preprocess_config,
            'model_config': model_config,
            'training_config': training_config,
            'evaluation': evaluation
        })
        
        # 7. Tour predictions
        predict_tour(model, timestamp, preprocess_config)
        
        # 8. Final logging
        training_time = (datetime.now() - time_start).total_seconds() / 60
        print(stylize(f"✅ Training completed in {training_time:.1f} minutes", colored.fg("green")))
        
        # 9. Save to registry
        try:
            save_model(
                artifacts=f'models/modern_model/{timestamp}',
                params={
                    'context': 'modern_transformer',
                    'timestamp': timestamp,
                    'training_time_min': training_time,
                    **preprocess_config,
                    **model_config,
                    **training_config
                },
                metrics=evaluation['model_metrics']
            )
        except Exception as e:
            print(f"⚠️  Warning: Could not save to registry: {e}")
    
    except Exception as e:
        print(stylize(f"❌ Training failed: {e}", colored.fg("red")))
        raise

if __name__ == '__main__':
    
    # Configuration for experiments
    times = 3
    
    for i in range(times):
            tf.keras.backend.clear_session()
            # Random hyperparameter selection (same as your original)
            config = {
                'maxlen_num': random.choice([15, 20]),
                'batch_size': random.choice([32]),
                'adam_beta_1': random.uniform(0.89, 0.91),
                'adam_beta_2': random.uniform(0.95, 0.99),
                'shuffle': random.choice([True]),
                
                # Modern architecture parameters
                'd_model': random.choice([256]),
                'num_heads': random.choice([8, 12]),
                'num_layers': random.choice([4, 6]),
                'dropout_rate': random.uniform(0.1, 0.3),
                'learning_rate': random.uniform(1e-5, 1e-3),
                'weight_decay': random.uniform(1e-5, 1e-3),
                'diversity_weight': random.uniform(0.005, 0.02),
                
                # Training parameters
                'epochs': 100,
                'patience': 10,
                'lr_patience': 4,
                'tensorboard': True,
            }
            
            # Fixed parameters
            config.update({
                'maxlen_img': config['maxlen_num'],
                'end': 2025,
                'start': 2020,
                'img': True,
                'binary': 'binary',
                'y_encoder': False,
                'num_cap': 999,
                'img_cap': 999,
                'resnet': False,
            })
            
            print(stylize(f"🎲 Starting experiment {i+1}/{times} with config:", colored.fg("blue")))
            for key, value in config.items():
                if isinstance(value, float):
                    print(f"   {key}: {value:.4f}")
                else:
                    print(f"   {key}: {value}")
            
            try:
                train(**config)
            except Exception as e:
                print(stylize(f"❌ Experiment {i+1} failed: {e}", colored.fg("red")))
                import ipdb, traceback, sys
                extype, value, tb = sys.exc_info()
                traceback.print_exc()
                ipdb.post_mortem(tb)
        
    print(stylize("🏁 All experiments completed!", colored.fg("green")))
        
