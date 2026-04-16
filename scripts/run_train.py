"""Thin wrapper to run training and print the MLflow run ID."""
import logging
import sys

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

from src.models.trainer import train

model, scorer, run_id = train(parquet_path="/app/data/raw/normal/features")
print("RUN_ID:", run_id, flush=True)
