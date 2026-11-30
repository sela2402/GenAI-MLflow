"""The GenAI app: answers questions about MLflow with the model we choose."""
import mlflow
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful assistant for data science students. "
    "Answer questions about MLflow in simple English, in under 100 words."
)

# Automatic tracing: every model call is recorded in MLflow.
mlflow.anthropic.autolog()
mlflow.openai.autolog()


def _ask_anthropic(model: str, question: str) -> str:
    from anthropic import Anthropic

    client = Anthropic()
    message = client.messages.create(
        model=model,
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    )
    return message.content[0].text


def _ask_openai(model: str, question: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


@mlflow.trace  # groups the whole function into one trace
def answer_question(question: str, provider: str, model: str) -> str:
    if provider == "anthropic":
        return _ask_anthropic(model, question)
    if provider == "openai":
        return _ask_openai(model, question)
    raise ValueError(f"Unknown provider: {provider}")
