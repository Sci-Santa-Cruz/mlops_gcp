
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from kfp.dsl import component, Input, Output, Dataset, Model, Metrics
from mlops_lib.decorators import mlops_split_dataset

@mlops_split_dataset
def split_data(df):
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop("Class", axis=1),
        df["Class"],
        test_size=0.2,
        random_state=42,
    )
    X_train["Class"] = y_train
    X_test["Class"] = y_test
    return X_train, X_test
