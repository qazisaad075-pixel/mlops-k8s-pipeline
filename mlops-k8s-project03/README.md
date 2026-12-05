# End-to-End MLOps Pipeline on Kubernetes (Pod Health & Crash Predictor)

Production-style MLOps and AIOps pipeline deploying a real-time Kubernetes cluster health and pod failure predictor on Minikube using Terraform, FastAPI, Docker, and Jenkins.

## Architecture & Tech Stack
- **Infrastructure as Code (IaC):** Terraform (`terraform/main.tf` — provisions `mlops-prod` namespace & `mlops-env-config` ConfigMap)
- **ML Model & Inference Dashboard:** Scikit-learn RandomForest + FastAPI (`app/main.py`, `aiops-ml-api:v1`)
- **Container Orchestration:** Kubernetes / Minikube (`k8s/deployment.yaml` — 3-replica Deployment + LoadBalancer Service)
- **CI/CD Automation:** Jenkins (`Jenkinsfile` & `mlops-k8s-pipeline` job)

## Project Structure
- `terraform/` — Kubernetes namespace and ConfigMap provisioning
- `app/` — FastAPI inference backend, interactive AIOps dashboard, and Dockerfile
- `k8s/` — 3-replica Kubernetes Deployment and LoadBalancer Service manifests
- `pipeline/` — ML training and pipeline definition artifacts
- `Jenkinsfile` — CI/CD verification pipeline
