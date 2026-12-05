resource "kubernetes_namespace" "mlops" {
  metadata {
    name = var.namespace_name
    labels = {
      project = "mlops-project-03"
      managed = "terraform"
    }
  }
}

resource "kubernetes_config_map" "mlops_config" {
  metadata {
    name      = "mlops-env-config"
    namespace = kubernetes_namespace.mlops.metadata[0].name
  }

  data = {
    MODEL_NAME  = "iris-classifier"
    MODEL_STAGE = "Production"
    REPLICAS    = "3"
  }
}
