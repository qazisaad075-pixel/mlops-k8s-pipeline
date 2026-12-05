import os
import json
import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from kfp import dsl, compiler
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# --- Component A: Load and Preprocess Data ---
@dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn", "pandas"])
def preprocess_data(output_dir: str = "artifacts") -> str:
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[Component A] Preprocessed data saved to {train_path} & {test_path}")
    return output_dir

# --- Component B: Train Model ---
@dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn", "pandas", "joblib"])
def train_model(data_dir: str = "artifacts") -> str:
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    X_train = train_df.drop("target", axis=1)
    y_train = train_df["target"]
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    model_path = os.path.join(data_dir, "iris_model.joblib")
    joblib.dump(clf, model_path)
    print(f"[Component B] Model trained and saved to {model_path}")
    return model_path

# --- Component C: Evaluate Model ---
@dsl.component(base_image="python:3.11-slim", packages_to_install=["scikit-learn", "pandas", "joblib"])
def evaluate_model(data_dir: str = "artifacts") -> float:
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    X_test = test_df.drop("target", axis=1)
    y_test = test_df["target"]
    clf = joblib.load(os.path.join(data_dir, "iris_model.joblib"))
    preds = clf.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    metrics = {"accuracy": acc, "report": classification_report(y_test, preds, output_dict=True)}
    metrics_path = os.path.join(data_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Component C] Evaluation Accuracy: {acc:.4f} | Metrics saved to {metrics_path}")
    return acc

# --- Kubeflow Pipeline Definition ---
@dsl.pipeline(
    name="iris-mlops-pipeline",
    description="End-to-End Iris Classification Pipeline for Project 03"
)
def iris_kfp_pipeline():
    prep_task = preprocess_data()
    train_task = train_model().after(prep_task)
    evaluate_model().after(train_task)

if __name__ == "__main__":
    # 1. Compile Kubeflow Pipeline to YAML (Task 4.3)
    compiler.Compiler().compile(
        pipeline_func=iris_kfp_pipeline,
        package_path="iris_pipeline.yaml"
    )
    print("[KFP] Compiled Kubeflow pipeline to iris_pipeline.yaml")

    # 2. Execute Pipeline Components & Capture Artifacts (Tasks 4.5 - 4.7)
    preprocess_data.python_func(ARTIFACTS_DIR)
    model_file = train_model.python_func(ARTIFACTS_DIR)
    accuracy = evaluate_model.python_func(ARTIFACTS_DIR)

    # 3. Register Model in MLflow & Transition Staging -> Production (Tasks 5.1 - 5.2)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Iris-Project03-Experiment")

    model_name = "iris-classifier"
    with mlflow.start_run(run_name="iris-rf-run") as run:
        clf = joblib.load(model_file)
        mlflow.log_param("n_estimators", 100)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_artifact(os.path.join(ARTIFACTS_DIR, "metrics.json"))
        mlflow.log_artifact("iris_pipeline.yaml")

        mlflow.sklearn.log_model(
            sk_model=clf,
            artifact_path="model",
            registered_model_name=model_name, serialization_format="cloudpickle"
        )

    client = MlflowClient()
    latest_version = client.get_latest_versions(model_name, stages=["None"])[0].version

    # Transition to Staging first
    client.transition_model_version_stage(
        name=model_name,
        version=latest_version,
        stage="Staging"
    )
    print(f"[MLflow] Model '{model_name}' v{latest_version} transitioned to Staging")

    # Transition from Staging -> Production
    client.transition_model_version_stage(
        name=model_name,
        version=latest_version,
        stage="Production",
        archive_existing_versions=True
    )
    print(f"[MLflow] Model '{model_name}' v{latest_version} transitioned from Staging -> Production!")
