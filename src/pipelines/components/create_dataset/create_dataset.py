
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from kfp.dsl import component, Input, Output, Dataset, Model, Metrics

@mlops_create_dataset
def create_dataset(output_dataset: Output[Dataset]):
    """Descarga el dataset Iris público de BigQuery y lo guarda como CSV."""
    import pandas as pd
    from google.cloud import bigquery

    # Cliente BigQuery (usa credenciales del entorno, en Vertex o Colab suele ser automático)
    client = bigquery.Client()

    # Query al dataset público
    query = """
        SELECT *
        FROM `bigquery-public-data.ml_datasets.iris`
    """

    df = client.query(query).to_dataframe()

    # Guardar el dataset como CSV
    df.to_csv(output_dataset.path, index=False)
