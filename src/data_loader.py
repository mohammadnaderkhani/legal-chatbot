
from pathlib import Path
import json

import pandas as pd
from datasets import load_dataset

DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "legal_qa.csv"
DATASET_NAME = "MeeraR/legal-qa-dataset"


def parse_metadata(value):
    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        try:
            result = json.loads(value)
            return result if isinstance(result, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    return {}


def normalize_columns(df):
    df = df.copy()

    normalized_names = [
        str(column).strip().lower()
        for column in df.columns
    ]

    grouped_columns = {}

    for index, name in enumerate(normalized_names):
        grouped_columns.setdefault(name, []).append(index)

    normalized_df = pd.DataFrame(index=df.index)

    for name, indexes in grouped_columns.items():
        columns = [
            df.iloc[:, index]
            for index in indexes
        ]

        combined = columns[0]

        for column in columns[1:]:
            combined = combined.combine_first(column)

        normalized_df[name] = combined

    return normalized_df


def load_legal_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH).fillna("")
    else:
        dataset = load_dataset(
            DATASET_NAME,
            split="train"
        )

        df = dataset.to_pandas()

        df.to_csv(DATA_PATH, index=False)

    df = normalize_columns(df)

    print("Dataset columns:", df.columns.tolist())
    print("Dataset shape:", df.shape)

    required_columns = ["question", "answer"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            f"Available columns: {df.columns.tolist()}"
        )

    if "metadata" not in df.columns:
        df["metadata"] = "{}"

    if "source" not in df.columns:
        df["source"] = ""

    df["question"] = df["question"].fillna("").astype(str)
    df["answer"] = df["answer"].fillna("").astype(str)
    df["source"] = df["source"].fillna("").astype(str)

    df["metadata"] = df["metadata"].apply(
        parse_metadata
    )

    valid_rows = (
        df["question"].str.strip().ne("")
        & df["answer"].str.strip().ne("")
    )

    df = df.loc[valid_rows].copy()

    return df.reset_index(drop=True)
