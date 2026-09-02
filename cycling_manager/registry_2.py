import minio
from minio import Minio
import mlflow
import os
import time

from tensorflow.keras import Model

MLFLOW_EXPERIMENT = os.getenv('MLFLOW_EXPERIMENT')
ARTIFACT_ROOT = os.getenv('ARTIFACT_ROOT')
MLFLOW_MODEL=os.getenv('MLFLOW_MODEL')

print(MLFLOW_EXPERIMENT, ARTIFACT_ROOT, MLFLOW_MODEL)

def save_model(model: Model = None,
               params: dict = None,
               metrics: dict = None,
               artifact: str = None,
               artifacts: str = None) -> None:
    """
    persist trained model, params and metrics
    """

    timestamp = time.strftime("%Y%m%d-%H%M%S")

    if os.environ.get("MODEL_TARGET") == "mlflow":
        
        try:
            mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=ARTIFACT_ROOT)
            print('created new experiment')
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
        except:
            print('experiment already exists')
            mlflow.set_experiment(MLFLOW_EXPERIMENT)


        # Log the model parameters to MLflow
        mlflow.end_run()
        with mlflow.start_run() as run:
            
            print("Active run_id: {}".format(run.info.run_id))
            
            mlflow.tensorflow.autolog()
            
            if params is not None:
                mlflow.log_params(params)

            if metrics is not None:
                mlflow.log_metrics(metrics)
            
            if artifact is not None:
                mlflow.log_artifact(artifact)
                
            if artifacts is not None:
                mlflow.log_artifacts(artifacts, artifact_path="preds")

            if model is not None:
                mlflow.tensorflow.log_model(model = model,
                                            artifact_path="model",
                                            registered_model_name=MLFLOW_MODEL,
                                            )