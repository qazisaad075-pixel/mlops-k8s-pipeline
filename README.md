# End-to-End MLOps & AIOps Pipeline on Kubernetes

Production-style MLOps pipeline deploying a real-time Kubernetes cluster health and pod failure predictor on Minikube using Terraform, FastAPI, Docker, and Jenkins.

## Architecture & Tech Stack
- **Infrastructure as Code (IaC):** Terraform (`mlops-k8s-project03/terraform/main.tf` — provisions `mlops-prod` namespace & `mlops-env-config` ConfigMap)
- **ML Model & Inference Dashboard:** Scikit-learn RandomForest + FastAPI (`mlops-k8s-project03/app/main.py`)
- **Container Orchestration:** Kubernetes / Minikube (`mlops-k8s-project03/k8s/deployment.yaml` — 3-replica Deployment + LoadBalancer Service)
- **CI/CD Automation:** Jenkins (`mlops-k8s-project03/Jenkinsfile` & `mlops-k8s-pipeline` job)

## Project Structure
- `mlops-k8s-project03/terraform/` — Kubernetes namespace and ConfigMap provisioning
- `mlops-k8s-project03/app/` — FastAPI inference backend, interactive AIOps dashboard, and Dockerfile
- `mlops-k8s-project03/k8s/` — 3-replica Kubernetes Deployment and LoadBalancer Service manifests
- `mlops-k8s-project03/pipeline/` — ML training and pipeline definition artifacts
- `mlops-k8s-project03/Jenkinsfile` — CI/CD verification pipeline

## Quick Start
1. **Provision Infrastructure:** `cd mlops-k8s-project03/terraform && terraform init && terraform apply -auto-approve`
2. **Deploy Workload:** `kubectl apply -f mlops-k8s-project03/k8s/deployment.yaml`
3. **Expose Dashboard:** `kubectl port-forward -n mlops-prod svc/iris-ml-service 8081:80`
