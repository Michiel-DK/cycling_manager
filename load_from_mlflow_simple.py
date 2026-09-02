#!/usr/bin/env python3
"""
Simple script to load and use the model directly from MLflow S3 storage.
Downloads the model weights and uses them for prediction.
"""

import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import os

# Get the model info
client = MlflowClient()
model_name = 'train_image_encoder'
version = 1

mv = client.get_model_version(model_name, version)
print(f"Model: {model_name} v{version}")
print(f"Run ID: {mv.run_id}")
print(f"Source: {mv.source}")

# The model is stored in S3 at: s3://cycling-predictor/{run_id}/artifacts/model
# MLflow can download it for us

print("\nDownloading model from S3...")
model_uri = f"models:/{model_name}/{version}"

# Just download the artifacts - don't try to load yet
artifact_path = mlflow.artifacts.download_artifacts(
    artifact_uri=model_uri,
    dst_path="./mlflow_downloaded"
)

print(f"Downloaded to: {artifact_path}")

# List what we got
import os
for root, dirs, files in os.walk(artifact_path):
    level = root.replace(artifact_path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    subindent = ' ' * 2 * (level + 1)
    for file in files:
        size = os.path.getsize(os.path.join(root, file))
        print(f'{subindent}{file} ({size:,} bytes)')

print("\n" + "="*80)
print("Model downloaded successfully!")
print("="*80)
print("\nThe model is in the TensorFlow SavedModel format.")
print("To use it, you need to rebuild the model architecture first,")
print("then load these weights.")
print("\nAlternatively, since this model was registered to MLflow from")
print("your training run, you can access the model parameters that were")
print("logged with it.")

# Get run details
run = client.get_run(mv.run_id)
print(f"\n" + "="*80)
print("Training Parameters:")
print("="*80)
for key, value in sorted(run.data.params.items()):
    print(f"  {key}: {value}")

print(f"\n" + "="*80)
print("Training Metrics:")
print("="*80)
for key, value in sorted(run.data.metrics.items()):
    print(f"  {key}: {value}")
