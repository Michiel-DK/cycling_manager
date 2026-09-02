import mlflow
from cycling_manager.models.image_encoder_enhanced import CyclingModel
from cycling_manager.sequence.sequences_image_encoder import get_test_sequences
from cycling_manager.mongodb import get_collection_mongo
import pandas as pd

# Load the model from MLflow
model_uri = "models:/train_image_encoder/1"
print(f"Loading model from: {model_uri}")
loaded_model = mlflow.keras.load_model(model_uri)

print(f"\nModel loaded successfully!")
print(f"Model type: {type(loaded_model)}")
print(f"\nModel summary:")
loaded_model.summary()

# Test with some data
print("\n=== Testing with sample data ===")
collection = get_collection_mongo('dev', 'new_pcs')
df = pd.DataFrame(list(collection.find()))

# Get test sequences
print("Generating test sequences...")
test_sequences = get_test_sequences(df, test_subset=['giro', 'tour', 'vuelta'], 
                                     test_year=2024, start_year=2019, end_year=2023,
                                     min_presence=5, shuffle=False, batchsize=32)

# Make predictions
print("\nMaking predictions...")
predictions = loaded_model.predict(test_sequences['test'], verbose=1)
print(f"\nPredictions shape: {predictions.shape}")
print(f"Sample predictions (first 5):")
print(predictions[:5, :5])
