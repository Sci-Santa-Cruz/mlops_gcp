
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
from kfp.dsl import Input, Output, Dataset, Metrics, Model
from mlops_lib import mlops_validate

@mlops_validate()
def validate_model(model, df_test):
    X_test, y_test = df_test.drop("Class", axis=1), df_test["Class"]
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return {"test_accuracy": acc}


