# src/model_training.py
import argparse
import joblib
import pandas as pd
from typing import Any
from pipeline_components import train, evaluate


def run_training(train_csv: str, test_csv: str, model_out: str, metrics_out: str) -> None:
    """Run training and evaluation using the pipeline components.

    Args:
        train_csv: Path to the training CSV file.
        test_csv: Path to the test CSV file.
        model_out: Path where the trained model will be written.
        metrics_out: Path where evaluation metrics JSON will be written.
    """
    model_path = train(train_csv, model_out)
    eval_path = evaluate(test_csv, model_path, metrics_out)
    print("Saved model to:", model_path)
    print("Saved metrics to:", eval_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/processed/train.csv")
    parser.add_argument("--test_csv", default="data/processed/test.csv")
    parser.add_argument("--model_out", default="models/model.pkl")
    parser.add_argument("--metrics_out", default="models/metrics.json")
    args = parser.parse_args()

    run_training(args.train_csv, args.test_csv, args.model_out, args.metrics_out)