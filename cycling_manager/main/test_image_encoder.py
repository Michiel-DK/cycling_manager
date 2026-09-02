"""
Test script for evaluating trained cycling prediction models.

This script:
1. Loads a pre-trained model from saved weights
2. Generates test data sequences
3. Evaluates the model on test set
4. Logs results to MLflow
5. Saves predictions and confusion matrix
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import argparse
from sklearn.metrics import confusion_matrix, classification_report
import json

# Disable MPS (Apple GPU) before importing TensorFlow
os.environ['TF_DISABLE_MPS'] = '1'

import tensorflow as tf
tf.config.run_functions_eagerly(True)

from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.sequence.sequences_image_encoder import get_full_sequence
from cycling_manager.models.image_encoder_enhanced import CyclingModel
from cycling_manager.registry_2 import save_model
from cycling_manager.utils import get_top_riders

from colorama import Fore, Style
import colored
from colored import stylize


def get_test_sequences(df, test_subset, maxlen_num=30, maxlen_img=30, img=True, 
                       binary='multi', y_encoder=False, num_cap=999, img_cap=999, resnet=False):
    """
    Generate test sequences from dataframe.
    
    Args:
        df: Full preprocessed dataframe
        test_subset: Test set rider/year/tour combinations
        maxlen_num: Maximum sequence length for numerical features
        maxlen_img: Maximum sequence length for image features
        img: Whether to include images
        binary: Classification type ('multi' for binary)
        y_encoder: Whether to include results in encoder
        num_cap: Result position cap for numerical features
        img_cap: Result position cap for image features
        resnet: Whether to use ResNet for images
        
    Returns:
        Tuple of test sequences
    """
    print(f"\n{Fore.CYAN}Generating test sequences...{Style.RESET_ALL}")
    
    X_decoder_num_test, y_decoder_test, X_encoder_num_test, \
    X_profile_decoder_test, X_finish_decoder_test, \
    X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test = \
        get_full_sequence(df, test_subset, maxlen_num=maxlen_num, maxlen_img=maxlen_img, 
                         img=img, binary=binary, y_encoder=y_encoder, 
                         num_cap=num_cap, img_cap=img_cap, resnet=resnet)
    
    print(f"{Fore.GREEN}✓ Test sequences generated{Style.RESET_ALL}")
    print(f"  Test samples: {len(y_decoder_test)}")
    
    return (X_decoder_num_test, y_decoder_test, X_encoder_num_test,
            X_profile_decoder_test, X_finish_decoder_test,
            X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test)


def evaluate_model(model_path, test_year=2025, start_year=2019, end_year=2024,
                  maxlen_num=30, maxlen_img=30, img=True, binary='multi',
                  num_cap=999, img_cap=999, pred_topn=20, pred_mask=3,
                  save_predictions=True, mlflow_logging=True):
    """
    Load model and evaluate on test set.
    
    Args:
        model_path: Path to saved model weights directory
        test_year: Year to use for testing
        start_year: Start year for training data
        end_year: End year for training data
        maxlen_num: Maximum sequence length for numerical features
        maxlen_img: Maximum sequence length for image features
        img: Whether to include images
        binary: Classification type
        num_cap: Result position cap for numerical features
        img_cap: Result position cap for image features
        pred_topn: Top N predictions to save
        pred_mask: Mask value for predictions
        save_predictions: Whether to save prediction files
        mlflow_logging: Whether to log to MLflow
        
    Returns:
        Dictionary of evaluation metrics
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    print(f"\n{Fore.BLUE}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.BLUE}Starting Model Evaluation - {timestamp}{Style.RESET_ALL}")
    print(f"{Fore.BLUE}{'='*60}{Style.RESET_ALL}\n")
    
    # 1. Load and preprocess data
    print(f"{Fore.CYAN}Step 1: Loading and preprocessing data...{Style.RESET_ALL}")
    df = preprocess(get_data(local=False))
    train, val, test = split(df, end=end_year, start=start_year)
    
    # Filter test set to specific year if needed
    if test_year:
        test = test[test['year'] == test_year]
        print(f"  Filtered test set to year {test_year}")
    
    print(f"  Test set size: {len(test)} riders")
    print(f"  Unique races: {test[['year', 'race_name']].drop_duplicates().values}")
    
    # 2. Generate test sequences
    print(f"\n{Fore.CYAN}Step 2: Generating test sequences...{Style.RESET_ALL}")
    start_time = datetime.now()
    
    X_decoder_num_test, y_decoder_test, X_encoder_num_test, \
    X_profile_decoder_test, X_finish_decoder_test, \
    X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test = \
        get_test_sequences(df, test, maxlen_num=maxlen_num, maxlen_img=maxlen_img,
                          img=img, binary=binary, num_cap=num_cap, img_cap=img_cap)
    
    sequence_time = (datetime.now() - start_time).total_seconds()
    print(f"  Sequence generation time: {sequence_time:.1f}s")
    
    # 3. Load pre-trained model
    print(f"\n{Fore.CYAN}Step 3: Loading pre-trained model...{Style.RESET_ALL}")
    print(f"  Model path: {model_path}")
    
    try:
        # Load model using the weights-only method
        cm = CyclingModel.load_model_weights_only(
            filepath=model_path,
            X_decoder_num_ls=X_decoder_num_test,
            y_decoder_ls=y_decoder_test,
            X_encoder_num_ls=X_encoder_num_test,
            X_profile_decoder_ls=X_profile_decoder_test,
            X_finish_decoder_ls=X_finish_decoder_test,
            X_profile_encoder_ls=X_profile_encoder_test,
            X_finish_encoder_ls=X_finish_encoder_test,
            y_img_encoder_ls=y_img_encoder_test
        )
        print(f"{Fore.GREEN}✓ Model loaded successfully{Style.RESET_ALL}")
        print(f"  Best threshold: {cm.best_threshold:.4f}")
        
    except Exception as e:
        print(f"{Fore.RED}✗ Error loading model: {e}{Style.RESET_ALL}")
        raise
    
    # 4. Pad sequences if needed
    pad_value = 21
    if y_decoder_test.shape[1] < pad_value:
        print(f"\n{Fore.YELLOW}Padding sequences to {pad_value}...{Style.RESET_ALL}")
        X_decoder_num_test = tf.keras.utils.pad_sequences(
            X_decoder_num_test, maxlen=pad_value, padding='post', value=-1000.)
        y_decoder_test = tf.keras.utils.pad_sequences(
            y_decoder_test, maxlen=pad_value, padding='post', value=-1000.)
    
    # 5. Evaluate model
    print(f"\n{Fore.CYAN}Step 4: Evaluating model on test set...{Style.RESET_ALL}")
    eval_start = datetime.now()
    
    eval_results = cm.evaluate_with_threshold(
        [X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test,
         X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test],
        y_decoder_test
    )
    
    eval_time = (datetime.now() - eval_start).total_seconds()
    
    print(f"\n{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.GREEN}Test Set Results:{Style.RESET_ALL}")
    print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}")
    print(f"  Threshold: {eval_results['threshold']:.4f}")
    print(f"  Accuracy:  {eval_results['accuracy']:.4f}")
    print(f"  Precision: {eval_results['precision']:.4f}")
    print(f"  Recall:    {eval_results['recall']:.4f}")
    print(f"  F1 Score:  {eval_results['f1_score']:.4f}")
    print(f"  ROC AUC:   {eval_results['roc_auc']:.4f}")
    print(f"  Specificity: {eval_results['specificity']:.4f}")
    print(f"{Fore.GREEN}{'='*60}{Style.RESET_ALL}\n")
    
    # 6. Generate predictions for analysis
    print(f"\n{Fore.CYAN}Step 5: Generating predictions...{Style.RESET_ALL}")
    preds, preds_proba = cm.predict_with_threshold(
        [X_encoder_num_test, X_profile_encoder_test, X_finish_encoder_test,
         X_decoder_num_test, X_profile_decoder_test, X_finish_decoder_test],
        threshold=cm.best_threshold
    )
    
    # Squeeze dimensions for binary classification
    if preds.ndim == 3 and preds.shape[-1] == 1:
        preds = preds[:, :, 0]
    if preds_proba.ndim == 3 and preds_proba.shape[-1] == 1:
        preds_proba = preds_proba[:, :, 0]
    
    # Calculate confusion matrix on filtered values
    mask = y_decoder_test != -1000.0
    y_true_filtered = y_decoder_test[mask].numpy().flatten()
    preds_filtered = preds[mask].flatten()
    
    cm_matrix = confusion_matrix(y_true_filtered, preds_filtered)
    
    print(f"\n{Fore.YELLOW}Confusion Matrix:{Style.RESET_ALL}")
    print(cm_matrix)
    print(f"  True Negatives:  {cm_matrix[0,0]:4d}")
    print(f"  False Positives: {cm_matrix[0,1]:4d}")
    print(f"  False Negatives: {cm_matrix[1,0]:4d}")
    print(f"  True Positives:  {cm_matrix[1,1]:4d}")
    
    # 7. Save predictions and results
    if save_predictions:
        print(f"\n{Fore.CYAN}Step 6: Saving predictions...{Style.RESET_ALL}")
        output_dir = f'results/test_eval_{timestamp}'
        os.makedirs(output_dir, exist_ok=True)
        
        # Save top predictions
        get_top_riders(preds, preds_proba, test, y_img_encoder_test, 
                      output_dir, pred_topn, pred_mask)
        
        # Save confusion matrix
        np.save(f'{output_dir}/confusion_matrix.npy', cm_matrix)
        
        # Save detailed metrics
        metrics_dict = {
            'timestamp': timestamp,
            'model_path': model_path,
            'test_year': test_year,
            'threshold': float(cm.best_threshold),
            'accuracy': float(eval_results['accuracy']),
            'precision': float(eval_results['precision']),
            'recall': float(eval_results['recall']),
            'f1_score': float(eval_results['f1_score']),
            'roc_auc': float(eval_results['roc_auc']),
            'specificity': float(eval_results['specificity']),
            'true_negatives': int(cm_matrix[0,0]),
            'false_positives': int(cm_matrix[0,1]),
            'false_negatives': int(cm_matrix[1,0]),
            'true_positives': int(cm_matrix[1,1]),
            'sequence_time_sec': sequence_time,
            'eval_time_sec': eval_time
        }
        
        with open(f'{output_dir}/metrics.json', 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        
        print(f"{Fore.GREEN}✓ Results saved to {output_dir}{Style.RESET_ALL}")
    
    # 8. Log to MLflow
    if mlflow_logging and os.getenv('MODEL_TARGET') == 'mlflow':
        print(f"\n{Fore.CYAN}Step 7: Logging to MLflow...{Style.RESET_ALL}")
        
        params = {
            'context': 'test_evaluation',
            'model_path': model_path,
            'test_year': test_year,
            'start_year': start_year,
            'end_year': end_year,
            'maxlen_num': maxlen_num,
            'maxlen_img': maxlen_img,
            'test_set_size': len(test),
            'test_races': str(test[['year', 'race_name']].drop_duplicates().values.tolist()),
            'threshold': cm.best_threshold,
            'pred_topn': pred_topn,
            'pred_mask': pred_mask
        }
        
        metrics = {
            'test_accuracy': eval_results['accuracy'],
            'test_precision': eval_results['precision'],
            'test_recall': eval_results['recall'],
            'test_f1_score': eval_results['f1_score'],
            'test_roc_auc': eval_results['roc_auc'],
            'test_specificity': eval_results['specificity'],
            'test_true_negatives': int(cm_matrix[0,0]),
            'test_false_positives': int(cm_matrix[0,1]),
            'test_false_negatives': int(cm_matrix[1,0]),
            'test_true_positives': int(cm_matrix[1,1]),
            'sequence_generation_time_sec': sequence_time,
            'evaluation_time_sec': eval_time
        }
        
        try:
            save_model(
                model=None,  # Don't save model again
                params=params,
                metrics=metrics,
                artifacts=output_dir if save_predictions else None
            )
            print(f"{Fore.GREEN}✓ Results logged to MLflow{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.YELLOW}⚠ MLflow logging failed: {e}{Style.RESET_ALL}")
    
    print(f"\n{Fore.BLUE}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.BLUE}Evaluation Complete!{Style.RESET_ALL}")
    print(f"{Fore.BLUE}{'='*60}{Style.RESET_ALL}\n")
    
    return metrics_dict if save_predictions else eval_results


def main():
    """Main function with CLI argument parsing."""
    parser = argparse.ArgumentParser(description='Test trained cycling prediction model')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to saved model weights directory')
    parser.add_argument('--test_year', type=int, default=2025,
                       help='Year to test on (default: 2025)')
    parser.add_argument('--start_year', type=int, default=2019,
                       help='Training data start year (default: 2019)')
    parser.add_argument('--end_year', type=int, default=2024,
                       help='Training data end year (default: 2024)')
    parser.add_argument('--maxlen_num', type=int, default=30,
                       help='Max sequence length for numerical features (default: 30)')
    parser.add_argument('--maxlen_img', type=int, default=30,
                       help='Max sequence length for images (default: 30)')
    parser.add_argument('--pred_topn', type=int, default=20,
                       help='Top N predictions to save (default: 20)')
    parser.add_argument('--pred_mask', type=int, default=3,
                       help='Prediction mask value (default: 3)')
    parser.add_argument('--no_save', action='store_true',
                       help='Disable saving predictions to disk')
    parser.add_argument('--no_mlflow', action='store_true',
                       help='Disable MLflow logging')
    
    args = parser.parse_args()
    
    # Run evaluation
    results = evaluate_model(
        model_path=args.model_path,
        test_year=args.test_year,
        start_year=args.start_year,
        end_year=args.end_year,
        maxlen_num=args.maxlen_num,
        maxlen_img=args.maxlen_img,
        pred_topn=args.pred_topn,
        pred_mask=args.pred_mask,
        save_predictions=not args.no_save,
        mlflow_logging=not args.no_mlflow
    )
    
    return results


if __name__ == '__main__':
    main()
