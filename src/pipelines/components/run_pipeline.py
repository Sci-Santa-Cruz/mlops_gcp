from kfp import Client
from pipelines.components.pipeline import mlops_pipeline

# Conecta con tu instancia de Kubeflow Pipelines
client = Client(host="http://localhost:8080/")

# Ejecuta el pipeline directamente desde la función
client.create_run_from_pipeline_func(
    mlops_pipeline,
    arguments={
        "bucket_name": "mi-bucket-mlops",
        "project_id": "mi-proyecto-gcp",
        "location": "us-central1",
    },
    experiment_name="iris-mlops-experiment",
)
