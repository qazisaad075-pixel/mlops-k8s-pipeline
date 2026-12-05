import os
import json
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("file:///workspace/mlruns")
mlflow.set_experiment("Iris-Project03-Experiment")

with open("artifacts/metrics.json") as f:
    metrics = json.load(f)

clf = joblib.load("artifacts/iris_model.joblib")
model_name = "iris-classifier"

with mlflow.start_run(run_name="iris-rf-run"):
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", metrics["accuracy"])
    mlflow.log_artifact("artifacts/metrics.json")
    mlflow.log_artifact("iris_pipeline.yaml")
    mlflow.sklearn.log_model(
        sk_model=clf,
        artifact_path="model",
        registered_model_name=model_name,
        serialization_format="cloudpickle"
    )

client = MlflowClient()
latest_version = client.get_latest_versions(model_name, stages=["None"])[0].version

client.transition_model_version_stage(name=model_name, version=latest_version, stage="Staging")
print(f"[MLflow] Model '{model_name}' v{latest_version} transitioned to Staging")

client.transition_model_version_stage(
    name=model_name,
    version=latest_version,
    stage="Production",
    archive_existing_versions=True
)
print(f"[MLflow] Model '{model_name}' v{latest_version} transitioned from Staging -> Production!")
