from kfp import dsl
from kfp import compiler

# local imports
from mlops_lib.decorators import mlops_create_dataset, mlops_train, mlops_validate
from mlops_lib.decorators import mlops_split_dataset
from mlops_lib.decorators import mlops_train
from mlops_lib.decorators import mlops_validate
from mlops_lib.decorators import mlops_deploy_model


# =====================================================
# Pipeline principal
# =====================================================
@dsl.pipeline(
    name="mlops-end-to-end-pipeline",
    description="Pipeline de MLOps completo con Kubeflow y GCS",
)
def mlops_pipeline(
    bucket_name: str,
    project_id: str,
    location: str = "us-central1",
    display_name_model: str = "iris-logistic-model",
    display_name_endpoint: str = "iris-endpoint",
):
    # Rutas dentro del bucket
    raw_dataset_path = "data/raw/iris.csv"
    train_dataset_path = "data/processed/train.csv"
    test_dataset_path = "data/processed/test.csv"
    model_path = "models/iris_model.joblib"
    metrics_path = "metrics/train_metrics.csv"

    # 1️⃣ Crear dataset desde BigQuery
    step_create = mlops_create_dataset(
        bucket_name=bucket_name,
        output_dataset_path=raw_dataset_path,
    )

    # 2️⃣ Split train/test
    step_split = mlops_split_dataset(
        bucket_name=bucket_name,
        input_dataset_path=raw_dataset_path,
        train_dataset_path=train_dataset_path,
        test_dataset_path=test_dataset_path,
    ).after(step_create)

    # 3️⃣ Entrenar modelo
    step_train = mlops_train(
        bucket_name=bucket_name,
        input_dataset_path=train_dataset_path,
        output_model_path=model_path,
        metrics_path=metrics_path,
    ).after(step_split)

    # 4️⃣ Validar modelo
    step_validate = mlops_validate(
        bucket_name=bucket_name,
        test_dataset_path=test_dataset_path,
        model_path=model_path,
    ).after(step_train)

    # 5️⃣ Deploy en Vertex AI
    step_deploy = mlops_deploy_model(
        project_id=project_id,
        location=location,
        bucket_name=bucket_name,
        model_path=model_path,
        display_name_model=display_name_model,
        display_name_endpoint=display_name_endpoint,
    ).after(step_validate)


# =====================================================
# Compilación del pipeline
# =====================================================
if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mlops_pipeline,
        package_path="mlops_pipeline.yaml"
    )

