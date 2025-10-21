# =====================================================
# components/mlops_components.py
# =====================================================

import functools
import pandas as pd
import joblib
from io import BytesIO, StringIO
from pathlib import Path
from google.cloud import storage
from kfp.dsl import component, Input, Output, Dataset, Metrics, Model


# =====================================================
# Crear dataset (y guardarlo en GCS)
# =====================================================
def mlops_create_dataset(base_image=None):
    """Decorador para funciones que generan datasets y los suben al bucket."""
    def decorator(func):
        @component(
            base_image=base_image or "python:3.10",
            packages_to_install=[
                "pandas==1.5.3",
                "google-cloud-storage==3.4.1",
            ],
        )
        @functools.wraps(func)
        def wrapper(bucket_name: str, output_dataset_path: str):
            """Genera dataset y lo sube a GCS."""
            df = func()  # El científico retorna un DataFrame

            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(output_dataset_path)

            csv_buffer = StringIO()
            df.to_csv(csv_buffer, index=False)
            blob.upload_from_string(csv_buffer.getvalue(), content_type="text/csv")

            print(f"Dataset guardado en: gs://{bucket_name}/{output_dataset_path}")

        return wrapper
    return decorator


# =====================================================
# Split dataset
# =====================================================
def mlops_split_dataset(func):
    """Decorador para dividir dataset en train/test desde GCS y guardar ambos en el bucket."""
    @component(
        base_image="python:3.12",
        packages_to_install=[
            "pandas==1.5.3",
            "scikit-learn==1.6.0",
            "google-cloud-storage==3.4.1",
        ],
    )
    def wrapper(bucket_name: str, input_dataset_path: str, train_dataset_path: str, test_dataset_path: str):
        client = storage.Client()
        bucket = client.bucket(bucket_name)

        # Descargar dataset
        blob = bucket.blob(input_dataset_path)
        df = pd.read_csv(BytesIO(blob.download_as_bytes()))

        # Aplicar función del científico
        X_train, X_test = func(df)

        # Subir a GCS
        for data, path in [(X_train, train_dataset_path), (X_test, test_dataset_path)]:
            buf = StringIO()
            data.to_csv(buf, index=False)
            bucket.blob(path).upload_from_string(buf.getvalue(), content_type="text/csv")

        print(f"Train y test guardados en: gs://{bucket_name}/...")

    return wrapper


# =====================================================
# Entrenamiento
# =====================================================
def mlops_train(func):
    """Entrena modelo con dataset en GCS y sube modelo + métricas al bucket."""
    @component(
        base_image="python:3.12",
        packages_to_install=[
            "pandas==1.5.3",
            "scikit-learn==1.6.0",
            "joblib==1.3.1",
            "google-cloud-storage==3.4.1",
        ],
    )
    def wrapper(bucket_name: str, input_dataset_path: str, output_model_path: str, metrics_path: str):
        client = storage.Client()
        bucket = client.bucket(bucket_name)

        # Descargar dataset
        df = pd.read_csv(BytesIO(bucket.blob(input_dataset_path).download_as_bytes()))

        # Entrenar modelo
        model, acc, aucRoc = func(df)

        # Subir modelo
        model_bytes = BytesIO()
        joblib.dump(model, model_bytes)
        model_bytes.seek(0)
        bucket.blob(output_model_path).upload_from_file(model_bytes, content_type="application/octet-stream")

        # Subir métricas
        metrics_str = f"accuracy,{acc}\naucRoc,{aucRoc}\n"
        bucket.blob(metrics_path).upload_from_string(metrics_str, content_type="text/csv")

        print(f"Modelo y métricas subidos a gs://{bucket_name}/")

    return wrapper


# =====================================================
# Validación del modelo
# =====================================================
def mlops_validate(base_image=None):
    """Valida modelo y loguea métricas en Kubeflow."""
    def decorator(func):
        @component(
            base_image=base_image or "python:3.12",
            packages_to_install=[
                "pandas==1.5.3",
                "scikit-learn==1.6.0",
                "joblib==1.3.1",
                "google-cloud-storage==3.4.1",
            ],
        )
        @functools.wraps(func)
        def wrapper(bucket_name: str, test_dataset_path: str, model_path: str, metrics: Output[Metrics]):
            client = storage.Client()
            bucket = client.bucket(bucket_name)

            # Descargar dataset de prueba y modelo
            df_test = pd.read_csv(BytesIO(bucket.blob(test_dataset_path).download_as_bytes()))
            model = joblib.load(BytesIO(bucket.blob(model_path).download_as_bytes()))

            # Calcular métricas
            model_metrics = func(model, df_test)
            for k, v in model_metrics.items():
                metrics.log_metric(k, v)
            print("Métricas validadas:", model_metrics)

        return wrapper
    return decorator


# =====================================================
# Deploy del modelo
# =====================================================
def mlops_deploy_model(func=None):
    """Sube modelo a Vertex AI y crea endpoint."""
    @component(
        base_image="python:3.12",
        packages_to_install=["google-cloud-aiplatform==1.66.0"],
    )
    def wrapper(project_id: str, location: str, bucket_name: str, model_path: str, display_name_model: str, display_name_endpoint: str):
        from google.cloud import aiplatform
        client = storage.Client()
        bucket = client.bucket(bucket_name)

        # Descargar modelo desde GCS a /tmp
        local_model_path = f"/tmp/{Path(model_path).name}"
        bucket.blob(model_path).download_to_filename(local_model_path)

        aiplatform.init(project=project_id, location=location)
        uploaded_model = aiplatform.Model.upload_scikit_learn_model_file(
            model_file_path=local_model_path,
            display_name=display_name_model,
            project=project_id,
            location=location,
        )

        endpoint = aiplatform.Endpoint.create(
            display_name=display_name_endpoint,
            project=project_id,
            location=location,
        )

        print(f"Modelo deployado en endpoint: {endpoint.resource_name}")

    return wrapper
