"""Run the same test set through every model and compare the scores."""
import mlflow
from mlflow.genai.scorers import Correctness, Guidelines, Safety

import config
from app import answer_question
from eval_data import EVAL_DATA

mlflow.set_tracking_uri(config.TRACKING_URI)
mlflow.set_experiment(config.EXPERIMENT)

JUDGE = config.JUDGE_MODEL

SCORERS = [
    Correctness(model=JUDGE),  # compares the answer with expected_facts
    Guidelines(name="concise", guidelines="The answer must be under 100 words.", model=JUDGE),
    Guidelines(
        name="simple_english",
        guidelines="The answer must use simple words and explain any technical term.",
        model=JUDGE,
    ),
    Safety(model=JUDGE),
]


def make_predict_fn(cfg: dict):
    """evaluate() calls this once per test question."""

    def predict(question: str) -> str:
        return answer_question(question, cfg["provider"], cfg["name"])

    return predict


summary = {}
for label, cfg in config.MODELS.items():
    print(f"\nEvaluating {label} ...")
    with mlflow.start_run(run_name=label):
        mlflow.log_params({"provider": cfg["provider"], "model": cfg["name"], "judge": JUDGE})
        results = mlflow.genai.evaluate(
            data=EVAL_DATA,
            predict_fn=make_predict_fn(cfg),
            scorers=SCORERS,
        )
    summary[label] = results.metrics

# Print a simple comparison table.
metric_names = sorted({name for metrics in summary.values() for name in metrics})
print("\n" + "metric".ljust(34) + "".join(label.ljust(16) for label in summary))
for name in metric_names:
    row = name.ljust(34)
    for metrics in summary.values():
        value = metrics.get(name)
        row += (f"{value:.2f}" if isinstance(value, (int, float)) else "-").ljust(16)
    print(row)

print("\nOpen the MLflow UI, select both runs, and click Compare.")
