#!/usr/bin/env python3
"""
Test script for MLflow registered model with same train/val/test parameters as training.
Loads the model from MLflow registry and evaluates it on the test set.
"""

import mlflow
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import json
import os
from colorama import Fore, Style

from cycling_manager.sequence.sequences_image_encoder import get_full_sequence
from cycling_manager.preprocessing.preprocess_v2 import get_data, preprocess, split
from cycling_manager.utils import get_top_riders

# Disable MPS (Apple GPU) to avoid Metal shader errors
os.environ['TF_DISABLE_MPS'] = '1'

import tensorflow as tf
from tensorflow import keras
tf.config.run_functions_eagerly(True)
tf.config.set_visible_devices([], 'GPU')


def preproc(end: int, start: int):
    """
    Get data, preprocess and split into train/val/test
    Same as training script.
    """
    df = preprocess(get_data(local=False))
    train, val, test = split(df, end, start)
    return df, train, val, test


def get_seq(df, subset, maxlen_num=30, maxlen_img=30, img=True, binary='dense_binary', 
            y_encoder=False, num_cap=999, img_cap=999, resnet=False):
    """
    Gets sequences for train/val/test.
    Same as training script.
    """
    X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, \
    X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls = \
        get_full_sequence(df, subset, maxlen_num=maxlen_num, maxlen_img=maxlen_img, 
                         img=img, binary=binary, y_encoder=y_encoder, 
                         num_cap=num_cap, img_cap=img_cap, resnet=resnet)
    
    return X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, \
           X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls


def calculate_metrics(y_true, y_pred, y_pred_proba, mask_value=-1000.0):
    """
    Calculate metrics filtering out masked values.
    """
    # Filter out masked values
    mask = y_true != mask_value
    y_true_filtered = y_true[mask].flatten()
    y_pred_filtered = y_pred[mask].flatten()
    y_pred_proba_filtered = y_pred_proba[mask].flatten()
    
    # Calculate metrics
    cm = confusion_matrix(y_true_filtered, y_pred_filtered)
    
    # Calculate basic metrics
    tn, fp, fn, tp = cm.ravel()
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    
    # Calculate AUC if possible
    try:
        auc = roc_auc_score(y_true_filtered, y_pred_proba_filtered)
    except:
        auc = None
    
    metrics = {
        'recall': recall,
        'precision': precision,
        'f1_score': f1,
        'accuracy': accuracy,
        'auc': auc,
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'total_samples': int(len(y_true_filtered)),
        'positive_samples': int(np.sum(y_true_filtered)),
        'negative_samples': int(len(y_true_filtered) - np.sum(y_true_filtered))
    }
    
    return metrics, cm


def test_model(
    model_name='train_image_encoder',
    model_version=1,
    # Same parameters as training
    end=2025,
    start=2020,
    maxlen_num=20,
    maxlen_img=20,
    img=True,
    binary='binary',
    y_encoder=False,
    num_cap=999,
    img_cap=999,
    resnet=False,
    threshold=0.5,
    output_dir='test_results'
):
    """
    Load model from MLflow and test with same parameters as training.
    
    Parameters match the training script defaults.
    """
    
    print(f"{Fore.CYAN}{'='*80}")
    print(f"Testing MLflow Model: {model_name} v{model_version}")
    print(f"{'='*80}{Style.RESET_ALL}\n")
    
    # Load model from MLflow
    print(f"{Fore.YELLOW}Loading model from MLflow...{Style.RESET_ALL}")
    
    # Use already downloaded model if it exists
    local_model_path = 'downloaded_models/data/model'
    if os.path.exists(local_model_path):
        print(f"  Using already downloaded model from: {local_model_path}")
        model_path = local_model_path
    else:
        model_uri = f"models:/{model_name}/{model_version}"
        local_path = mlflow.artifacts.download_artifacts(model_uri)
        model_path = os.path.join(local_path, 'data', 'model')
    
    # Load the Keras model (compile=False to skip custom metrics)
    model = keras.models.load_model(model_path, compile=False)
    print(f"{Fore.GREEN}✓ Model loaded successfully (inference mode)!{Style.RESET_ALL}\n")
    
    # Get model metadata
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    mv = client.get_model_version(model_name, model_version)
    
    print(f"{Fore.CYAN}Model Information:{Style.RESET_ALL}")
    print(f"  Run ID: {mv.run_id}")
    print(f"  Created: {datetime.fromtimestamp(mv.creation_timestamp/1000)}")
    print(f"  Source: {mv.source}\n")
    
    # Prepare data with same parameters as training
    print(f"{Fore.YELLOW}Preparing data (end={end}, start={start})...{Style.RESET_ALL}")
    time_start = datetime.now()
    
    df, train, val, test = preproc(end, start)
    
    print(f"{Fore.CYAN}Data splits:{Style.RESET_ALL}")
    print(f"  Train: {len(train)} samples")
    print(f"  Val:   {len(val)} samples")
    print(f"  Test:  {len(test)} samples\n")
    
    # Get test sequences
    print(f"{Fore.YELLOW}Generating test sequences...{Style.RESET_ALL}")
    X_decoder_num_test, y_decoder_test, X_encoder_num_test, \
    X_profile_decoder_test, X_finish_decoder_test, \
    X_profile_encoder_test, X_finish_encoder_test, y_img_encoder_test = \
        get_seq(df, test, maxlen_num=maxlen_num, maxlen_img=maxlen_img, 
               img=img, binary=binary, y_encoder=y_encoder, 
               num_cap=num_cap, img_cap=img_cap, resnet=resnet)
    
    print(f"{Fore.GREEN}✓ Test sequences generated{Style.RESET_ALL}")
    print(f"  X_encoder_num: {X_encoder_num_test.shape}")
    print(f"  X_profile_encoder: {X_profile_encoder_test.shape}")
    print(f"  X_finish_encoder: {X_finish_encoder_test.shape}")
    print(f"  X_decoder_num: {X_decoder_num_test.shape}")
    print(f"  X_profile_decoder: {X_profile_decoder_test.shape}")
    print(f"  X_finish_decoder: {X_finish_decoder_test.shape}")
    print(f"  y_decoder: {y_decoder_test.shape}\n")
    
    # Make predictions
    print(f"{Fore.YELLOW}Making predictions on test set...{Style.RESET_ALL}")
    predictions = model.predict([
        X_encoder_num_test,
        X_profile_encoder_test,
        X_finish_encoder_test,
        X_decoder_num_test,
        X_profile_decoder_test,
        X_finish_decoder_test
    ], verbose=1)
    
    # Handle shape (squeeze if needed)
    if predictions.ndim == 3 and predictions.shape[-1] == 1:
        predictions = predictions[:, :, 0]
    
    print(f"{Fore.GREEN}✓ Predictions completed{Style.RESET_ALL}")
    print(f"  Shape: {predictions.shape}\n")
    
    # Convert to binary predictions
    preds_binary = (predictions > threshold).astype(int)
    
    # Calculate metrics
    print(f"{Fore.YELLOW}Calculating metrics...{Style.RESET_ALL}")
    metrics, cm = calculate_metrics(y_decoder_test, preds_binary, predictions)
    
    # Print results
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"TEST RESULTS (threshold={threshold})")
    print(f"{'='*80}{Style.RESET_ALL}\n")
    
    print(f"{Fore.GREEN}Performance Metrics:{Style.RESET_ALL}")
    print(f"  Recall:    {metrics['recall']:.4f} ({metrics['true_positives']}/{metrics['true_positives']+metrics['false_negatives']} winners caught)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    if metrics['auc'] is not None:
        print(f"  AUC:       {metrics['auc']:.4f}")
    
    print(f"\n{Fore.CYAN}Confusion Matrix:{Style.RESET_ALL}")
    print(f"                Predicted")
    print(f"              Neg      Pos")
    print(f"Actual Neg  {metrics['true_negatives']:6d}  {metrics['false_positives']:6d}")
    print(f"       Pos  {metrics['false_negatives']:6d}  {metrics['true_positives']:6d}")
    
    print(f"\n{Fore.CYAN}Class Distribution:{Style.RESET_ALL}")
    print(f"  Total samples:    {metrics['total_samples']}")
    print(f"  Positive (1):     {metrics['positive_samples']} ({100*metrics['positive_samples']/metrics['total_samples']:.2f}%)")
    print(f"  Negative (0):     {metrics['negative_samples']} ({100*metrics['negative_samples']/metrics['total_samples']:.2f}%)")
    
    # Find optimal threshold
    print(f"\n{Fore.YELLOW}Finding optimal threshold...{Style.RESET_ALL}")
    best_f1 = 0
    best_threshold = threshold
    
    mask = y_decoder_test != -1000.0
    y_true_flat = y_decoder_test[mask].flatten()
    y_pred_proba_flat = predictions[mask].flatten()
    
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred_t = (y_pred_proba_flat > t).astype(int)
        cm_t = confusion_matrix(y_true_flat, y_pred_t)
        tn, fp, fn, tp = cm_t.ravel()
        
        recall_t = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision_t = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1_t = 2 * (precision_t * recall_t) / (precision_t + recall_t) if (precision_t + recall_t) > 0 else 0
        
        if f1_t > best_f1:
            best_f1 = f1_t
            best_threshold = t
    
    print(f"{Fore.GREEN}✓ Best threshold: {best_threshold:.4f} (F1={best_f1:.4f}){Style.RESET_ALL}\n")
    
    # Top predictions
    print(f"{Fore.YELLOW}Getting top predictions...{Style.RESET_ALL}")
    top_riders = get_top_riders(test, predictions, topn=20, mask=3)
    
    print(f"\n{Fore.CYAN}Top 20 Predictions:{Style.RESET_ALL}")
    for idx, row in top_riders.head(20).iterrows():
        print(f"  {row['rider']:30s} - {row['race_name']:20s} ({row['year']}) - Score: {row['score']:.4f}")
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    # Save metrics
    results = {
        'model_name': model_name,
        'model_version': model_version,
        'run_id': mv.run_id,
        'test_timestamp': timestamp,
        'parameters': {
            'end': end,
            'start': start,
            'maxlen_num': maxlen_num,
            'maxlen_img': maxlen_img,
            'img': img,
            'binary': binary,
            'y_encoder': y_encoder,
            'num_cap': num_cap,
            'img_cap': img_cap,
            'resnet': resnet,
            'threshold': threshold
        },
        'metrics': metrics,
        'best_threshold': float(best_threshold),
        'best_f1': float(best_f1)
    }
    
    results_file = os.path.join(output_dir, f'test_results_{timestamp}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{Fore.GREEN}✓ Results saved to: {results_file}{Style.RESET_ALL}")
    
    # Save confusion matrix
    cm_file = os.path.join(output_dir, f'confusion_matrix_{timestamp}.npy')
    np.save(cm_file, cm)
    print(f"{Fore.GREEN}✓ Confusion matrix saved to: {cm_file}{Style.RESET_ALL}")
    
    # Save top predictions
    top_file = os.path.join(output_dir, f'top_predictions_{timestamp}.csv')
    top_riders.to_csv(top_file, index=False)
    print(f"{Fore.GREEN}✓ Top predictions saved to: {top_file}{Style.RESET_ALL}")
    
    # Save predictions
    pred_file = os.path.join(output_dir, f'predictions_{timestamp}.npy')
    np.save(pred_file, predictions)
    print(f"{Fore.GREEN}✓ All predictions saved to: {pred_file}{Style.RESET_ALL}")
    
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"Testing Complete!")
    print(f"{'='*80}{Style.RESET_ALL}\n")
    
    return model, predictions, metrics


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test MLflow model with same parameters as training')
    parser.add_argument('--model_name', type=str, default='train_image_encoder',
                       help='MLflow model name')
    parser.add_argument('--model_version', type=int, default=1,
                       help='MLflow model version')
    parser.add_argument('--end', type=int, default=2025,
                       help='End year for data split')
    parser.add_argument('--start', type=int, default=2020,
                       help='Start year for data split')
    parser.add_argument('--maxlen_num', type=int, default=20,
                       help='Max length for numerical sequences')
    parser.add_argument('--maxlen_img', type=int, default=20,
                       help='Max length for image sequences')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    parser.add_argument('--output_dir', type=str, default='test_results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    test_model(
        model_name=args.model_name,
        model_version=args.model_version,
        end=args.end,
        start=args.start,
        maxlen_num=args.maxlen_num,
        maxlen_img=args.maxlen_img,
        threshold=args.threshold,
        output_dir=args.output_dir
    )
