
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from mlops_lib import mlops_train 

@mlops_train
def train_model(df):
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop("Class", axis=1),
        df["Class"],
        test_size=0.2,
        random_state=42,
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    aucRoc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr")

    return model, acc, aucRoc

