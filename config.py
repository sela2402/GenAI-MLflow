"""Settings for the model comparison demo. Edit this file to change what is tested."""
import os
from dotenv import load_dotenv

load_dotenv()

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT = "model-comparison-demo"

# Models to compare. The label is the run name you will see in MLflow.
# Check the exact model names in your provider's docs, because they change often.
MODELS = {
    "haiku-5.5": {"provider": "anthropic", "name": "claude-haiku-5-5"},
    "sonnet-5.5": {"provider": "anthropic", "name": "claude-sonnet-5-5"},
    # Example for OpenAI (replace with a real model name from OpenAI's docs):
    # "openai-small": {"provider": "openai", "name": "<openai-model-name>"},
}

# The judge model grades every answer. Note the format: provider:/model-name
# Tip: use a stronger model than the one being graded, so it does not favor its own style.
JUDGE_MODEL = "anthropic:/claude-sonnet-5-5"
