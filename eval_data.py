"""Test questions with the facts a good answer should contain."""

EVAL_DATA = [
    {
        "inputs": {"question": "What does mlflow.openai.autolog() do?"},
        "expectations": {"expected_facts": ["It automatically traces OpenAI API calls."]},
    },
    {
        "inputs": {"question": "What is the MLflow Prompt Registry used for?"},
        "expectations": {"expected_facts": ["It stores and versions prompt templates."]},
    },
    {
        "inputs": {"question": "Which function runs a GenAI evaluation in MLflow 3?"},
        "expectations": {"expected_facts": ["mlflow.genai.evaluate() runs the evaluation."]},
    },
    {
        "inputs": {"question": "What is a trace in MLflow?"},
        "expectations": {
            "expected_facts": ["A trace records the inputs, outputs and steps of one run of an application."]
        },
    },
    {
        "inputs": {"question": "What is a scorer in MLflow GenAI evaluation?"},
        "expectations": {"expected_facts": ["A scorer grades the outputs of an application."]},
    },
    {
        "inputs": {"question": "How do I start the MLflow server on my computer?"},
        "expectations": {"expected_facts": ["Run the command: mlflow server."]},
    },
]
