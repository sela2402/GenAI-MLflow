"""Smoke test: ask one question to every model. Run this first."""
import mlflow

import config
from app import answer_question

mlflow.set_tracking_uri(config.TRACKING_URI)
mlflow.set_experiment(config.EXPERIMENT)

QUESTION = "What is a trace in MLflow?"

for label, cfg in config.MODELS.items():
    print(f"\n=== {label} ===")
    print(answer_question(QUESTION, cfg["provider"], cfg["name"]))

print("\nDone. Open the Traces tab in the MLflow UI to see the calls.")
