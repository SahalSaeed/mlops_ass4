# src/pipeline_components.py
import os
import json
import subprocess
from typing import NamedTuple

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# NOTE: kfp import is only required when compiling or running in KFP env
import kfp
from kfp.components import create_component_from_func

def data_fetch(repo_url: str, data_path: str, destination_csv: str) -> str:
        """Fetch a single versioned data file from a DVC repository.

        This function uses `dvc get` to download a file from `repo_url` at
        `data_path` and save it to `destination_csv`.

        Args:
                repo_url: URL or local path to the DVC-enabled repository.
                data_path: Path to the tracked file inside the repository.
                destination_csv: Local path where the fetched CSV will be written.

        Returns:
                The `destination_csv` path on success.
        """
        cmd = ["dvc", "get", repo_url, data_path, "-o", destination_csv]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)
        return destination_csv

PreprocessOutputs = NamedTuple('PreprocessOutputs', [('train_csv', str), ('test_csv', str)])


def preprocess(source_csv_path: str, train_csv_path: str, test_csv_path: str, test_fraction: float = 0.2, seed: int = 42) -> PreprocessOutputs:
    """Load raw CSV, clean, scale features and split into train/test CSVs.

    Args:
        source_csv_path: Path to the input CSV file to preprocess.
        train_csv_path: Path where training CSV will be written.
        test_csv_path: Path where test CSV will be written.
        test_fraction: Fraction of data to reserve for testing (0.0 - 1.0).
        seed: Random seed for deterministic splitting.

    Returns:
        A `PreprocessOutputs` NamedTuple with `train_csv` and `test_csv` paths.
    """
    df = pd.read_csv(source_csv_path)
    df = df.dropna().reset_index(drop=True)

    # Assume last column is target
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_fraction, random_state=seed)

    # Save as CSVs (no header, consistent with downstream components)
    train_df = pd.DataFrame(np.hstack([X_train, y_train.reshape(-1, 1)]))
    test_df = pd.DataFrame(np.hstack([X_test, y_test.reshape(-1, 1)]))

    train_df.to_csv(train_csv_path, index=False, header=False)
    test_df.to_csv(test_csv_path, index=False, header=False)

    # Persist scaler for reproducibility
    scaler_path = os.path.splitext(train_csv_path)[0] + "_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    return PreprocessOutputs(train_csv=train_csv_path, test_csv=test_csv_path)

def train(train_csv_path: str, model_output_path: str, n_trees: int = 100, seed: int = 42) -> str:
    """Train a RandomForestRegressor on the provided training CSV and persist model.

    Args:
        train_csv_path: Path to training CSV (no header, target in last column).
        model_output_path: Path where the trained model (joblib) will be written.
        n_trees: Number of trees for RandomForest.
        seed: Random seed for reproducibility.

    Returns:
        The `model_output_path` after successful save.
    """
    import pandas as pd

    data = pd.read_csv(train_csv_path, header=None)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    model = RandomForestRegressor(n_estimators=n_trees, random_state=seed)
    model.fit(X, y)

    joblib.dump(model, model_output_path)
    return model_output_path

def evaluate(test_csv_path: str, model_path: str, metrics_path: str) -> str:
    """Evaluate the saved model against test data and write metrics JSON.

    Args:
        test_csv_path: Path to test CSV (no header, target in last column).
        model_path: Path to the persisted model file (joblib).
        metrics_path: Path where JSON metrics will be written.

    Returns:
        The `metrics_path` after writing metrics.
    """
    import pandas as pd

    data = pd.read_csv(test_csv_path, header=None)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values

    model = joblib.load(model_path)
    preds = model.predict(X)
    rmse = mean_squared_error(y, preds, squared=False)
    r2 = r2_score(y, preds)

    metrics = {"rmse": float(rmse), "r2": float(r2)}
    with open(metrics_path, "w") as f:
        json.dump(metrics, f)

    return metrics_path

# --- compile into component YAMLs (run locally to generate YAMLs) ---
if __name__ == "__main__":
    # change `base_image` if you build a custom one that includes dvc/kfp deps
    base_image = "python:3.10-slim"

    create_component_from_func(func=data_fetch, output_component_file="../components/data_fetch_component.yaml", base_image=base_image)
    create_component_from_func(func=preprocess, output_component_file="../components/preprocess_component.yaml", base_image=base_image)
    create_component_from_func(func=train, output_component_file="../components/train_component.yaml", base_image=base_image)
    create_component_from_func(func=evaluate, output_component_file="../components/evaluate_component.yaml", base_image=base_image)
    print("Components compiled into ../components/")
