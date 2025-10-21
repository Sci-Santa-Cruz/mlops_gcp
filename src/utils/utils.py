"""Métodos útiles para el proyecto"""

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data_local(df):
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
