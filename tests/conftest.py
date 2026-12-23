import os
import json
import pytest
import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA


@pytest.fixture(scope="session")
def ci_artifacts(tmp_path_factory):

    if os.getenv("CI") != "true":
        return None

    root = tmp_path_factory.mktemp("ipc_ci")

    (root / "models").mkdir()
    (root / "data/processed").mkdir(parents=True)

    rng = np.random.default_rng(42)

    values = 100 + np.cumsum(
        rng.normal(0.3, 0.2, 48)
    )

    model = ARIMA(values, order=(1, 1, 0)).fit()

    model.save(root / "models/arima.pkl")

    df = pd.DataFrame({
        "date": pd.date_range(
            "2022-01-01", periods=48, freq="MS"
        ),
        "ipc": values
    })

    df.to_csv(
        root / "data/processed/ipc_clean.csv",
        index=False
    )

    with open(root / "models/model_info.json", "w") as f:
        json.dump({
            "model": "IPC-CI-Test",
            "version": "test"
        }, f)

    return root