
import os
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"
PARAMS_FILE = ROOT / "params.yaml"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df["text"], train_df["queue"]
    X_test, y_test = test_df["text"], test_df["queue"]

    with open(PARAMS_FILE, "r") as f:
        params = yaml.safe_load(f)
    config = params.get("train", {})

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=config.get("max_features", 5000),
                ngram_range=(
                    config.get("ngram_min", 1),
                    config.get("ngram_max", 2)
                ),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                C=config.get("regularization_C", 1.0),
                max_iter=config.get("max_iter", 1000),
                random_state=42
            )
        )
    ])

    with mlflow.start_run(run_name="tfidf-logistic-regression"):
        mlflow.log_params(config)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, average="weighted", zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, average="weighted", zero_division=0
            )
        }

        mlflow.log_metrics(metrics)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / "ticket_router_model.pkl"

        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model"
        )

        print("Model evaluation:")
        for name, value in metrics.items():
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
