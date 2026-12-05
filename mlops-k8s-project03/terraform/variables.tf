variable "kubeconfig_path" {
  description = "Path to kubeconfig file"
  type        = string
  default     = "~/.kube/config"
}

variable "kube_context" {
  description = "Kubernetes cluster context"
  type        = string
  default     = "minikube"
}

variable "namespace_name" {
  description = "Namespace for MLOps deployment"
  type        = string
  default     = "mlops-prod"
}
