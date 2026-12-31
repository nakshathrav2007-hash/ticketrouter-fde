
import re
import yaml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/raw/tickets.csv"
OUTPUT_DIR = ROOT / "data/processed"
PARAMS_FILE = ROOT / "params.yaml"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load parameters from params.yaml
    with open(PARAMS_FILE, "r") as f:
        params = yaml.safe_load(f)
    config = params.get("preprocess", {})

    df = pd.read_csv(INPUT_FILE)

    df["text"] = (
         df["subject"].fillna("") + " " +
         df["description"].fillna("")
    ).apply(clean_text)

    df = df[["ticket_id", "text", "queue"]]
    df = df.dropna()
    df = df.drop_duplicates(subset=["ticket_id"])

    train_df, test_df = train_test_split(
        df,
        test_size=config.get("test_size", 0.2),
        random_state=config.get("random_state", 42),
        stratify=df["queue"]
    )

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("Preprocessing completed")
    print("Total records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))


if __name__ == "__main__":
    main()
