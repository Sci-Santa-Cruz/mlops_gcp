
from google.cloud import aiplatform
from pathlib import Path

@mlops_deploy_model
def deploy_model(model_path: str, project_id: str, location: str, display_name: str):
    from google.cloud import aiplatform

    aiplatform.init(project=project_id, location=location)

    # Subir modelo
    uploaded_model = aiplatform.Model.upload_scikit_learn_model_file(
        model_file_path=model_path,
        display_name=display_name,
        project=project_id,
        location=location,
    )

    # Crear endpoint
    endpoint = aiplatform.Endpoint.create(
        display_name=f"{display_name}_endpoint",
        project=project_id,
        location=location,
    )

    # Desplegar modelo
    uploaded_model.deploy(
        endpoint=endpoint,
        deployed_model_display_name=f"{display_name}_deployment",
        machine_type="n1-standard-4",
        traffic_split={"0": 100},
    )

    return f"Modelo {display_name} desplegado correctamente en {endpoint.resource_name}"
