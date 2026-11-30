"""The GenAI app: answers questions about MLflow with the model we choose."""
import mlflow
from dotenv import load_dotenv
from mlflow.anthropic import autolog as anthropic_autolog
from mlflow.openai import autolog as openai_autolog

load_dotenv()

SYSTEM_PROMPT = (
    "You are a helpful assistant for data science students. "
    "Answer questions about MLflow in simple English, in under 100 words."
)

# Automatic tracing: every model call is recorded in MLflow.
anthropic_autolog()
openai_autolog()


def _ask_anthropic(model: str, question: str) -> str:
    from anthropic import Anthropic
    from anthropic.types import TextBlock

    client = Anthropic()
    message = client.messages.create(
        model=model,
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": question}],
    )
    text_blocks = [block.text for block in message.content if isinstance(block, TextBlock)]
    return "\n".join(text_blocks) if text_blocks else ""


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
    content = response.choices[0].message.content
    return content if content is not None else ""


@mlflow.trace  # groups the whole function into one trace
def answer_question(question: str, provider: str, model: str) -> str:
    if provider == "anthropic":
        return _ask_anthropic(model, question)
    if provider == "openai":
        return _ask_openai(model, question)
    raise ValueError(f"Unknown provider: {provider}")
