import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest,  f_classif
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report


from credit_predictor.preprocessors import (
    UnknownToNaN,
    ColumnDropper,
    CategoricalImputer,
    NumericalImputer,
    OneHotEncoder,
)
from credit_predictor.data_manager import save_pipeline


RANSOM_STATE = 42

COLS_TO_DROP = ["default", "duration"]


NUM_COLS = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
]

CAT_COLS = [
    "job", "marital", "education", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]

def load_data(path:str = r"Q:\PythonProjects\pythonProject\INSA\Pylypiv-Ruslan\part_1\data\bank-additional-full.csv"):
    df = pd.read_csv(path, sep=";")
    X = df.drop("y", axis=1)
    y = df["y"].map({"yes": 1, "no": 0})
    return X, y


def build_pipeline():
    pipe = Pipeline(
        [
            ("drop_colls", ColumnDropper(columns=COLS_TO_DROP)),

            ("unknown_to_nan", UnknownToNaN()),

            ("cat_imputer", CategoricalImputer(variables=CAT_COLS, fill_value="Missing")),

            ("num_imputer", NumericalImputer(variables=NUM_COLS)),

            ("encoder", OneHotEncoder(variables=CAT_COLS)),

            ("scaler", StandardScaler()),

            ("selector", SelectKBest(score_func=f_classif, k=20)),

            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                alpha=0.001,
                learning_rate= 'adaptive',
                random_state=RANSOM_STATE,
            )),
        ]
    )
    return pipe


def run_training():
    X, Y = load_data()
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=RANSOM_STATE, stratify=Y)

    pipe = build_pipeline()
    pipe.fit(X_train, Y_train)

    y_pred = pipe.predict(X_test)

    acc = accuracy_score(Y_test, y_pred)
    f1 = f1_score(Y_test, y_pred, average='weighted')

    print(f"MLP Test Accuracy:  {acc:.4f}")
    print(f"MLP Test F1-score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(Y_test, y_pred))

    save_pipeline(pipe)

    return pipe



if __name__ == "__main__":
    run_training()