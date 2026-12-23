import pandas as pd
from pathlib import Path

INPUT = Path("data/processed/ipc_clean.csv")
OUTPUT = Path("data/processed/ipc_features.csv")


def create_features():
    df = pd.read_csv(INPUT, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for lag in [1, 2, 3, 6, 12]:
        df[f"lag_{lag}"] = df["ipc"].shift(lag)

    df["rolling_mean_3"] = (
        df["ipc"].shift(1).rolling(3).mean()
    )

    df["rolling_mean_6"] = (
        df["ipc"].shift(1).rolling(6).mean()
    )

    df["month"] = df["date"].dt.month

    df = df.dropna().reset_index(drop=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("Feature Engineering terminé :", df.shape)


if __name__ == "__main__":
    create_features()