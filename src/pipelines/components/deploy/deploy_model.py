
from kfp.dsl import component
from kfp.dsl import Input
from kfp.dsl import Model


@component(
    base_image="gcr.io/deeplearning-platform-release/tf2-cpu.2-6:latest",
    packages_to_install=["google-cloud-aiplatform"],
)
def deploy_model(
    project_id: str,
    location: str,
    model: Input[Model],
    display_name_model: str = "Model_v1",
    display_name_endpoint: str = "Endpoint_v1",
    deployed_model_name: str = "Deployment_v1",
    machine_type: str = "n1-standard-4",
):
    """
    Componente para subir y desplegar un modelo en Vertex AI.

    Args:
        project_id: ID del proyecto GCP.
        location: Región de GCP.
        model: Objeto KFP Input[Model] que contiene el modelo a desplegar.
        display_name_model: Nombre a mostrar del modelo en AI Platform.
        display_name_endpoint: Nombre a mostrar del endpoint en AI Platform.
        deployed_model_name: Nombre a mostrar de la versión desplegada del modelo.
        machine_type: Tipo de máquina para el despliegue.
    """
    from pathlib import Path
    from google.cloud import aiplatform

    # Inicializa AI Platform
    aiplatform.init(project=project_id, location=location)

    # Subir modelo
    uploaded_model = aiplatform.Model.upload_scikit_learn_model_file(
        model_file_path=str(Path(model.path)),
        display_name=display_name_model,
        project=project_id,
        location=location,
    )

    # Crear endpoint
    endpoint = aiplatform.Endpoint.create(
        display_name=display_name_endpoint,
        project=project_id,
        location=location,
    )

    # Desplegar modelo
    uploaded_model.deploy(
        machine_type=machine_type,
        endpoint=endpoint,
        traffic_split={"0": 100},
        deployed_model_display_name=deployed_model_name,
    )
