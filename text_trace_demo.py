"""Standalone text-tracing demo with success and expected-error paths."""

import os
import time
from typing import Any

import mlflow
from mlflow.deployments import get_deploy_client

from uc_tracing_common import configure_tracing_destination


@mlflow.trace
def fetch_user_context(user_id: str) -> dict[str, Any]:
    """Simulate retrieval of user profile/context."""
    time.sleep(0.1)
    return {"user_id": user_id, "tier": "gold", "region": "apac", "language": "en"}


@mlflow.trace
def retrieve_knowledge(query: str) -> list[dict[str, Any]]:
    """Simulate retrieval of relevant knowledge snippets."""
    time.sleep(0.15)
    return [
        {"doc_id": "kb-1", "score": 0.92, "snippet": "MLflow traces show nested spans."},
        {"doc_id": "kb-2", "score": 0.88, "snippet": "UC destination stores OTEL tables."},
        {"doc_id": "kb-3", "score": 0.81, "snippet": "Capture input/output for each step."},
    ]


@mlflow.trace
def build_prompt(
    user_question: str, user_context: dict[str, Any], retrieved_docs: list[dict[str, Any]]
) -> str:
    """Build a compact prompt from user context and retrieved docs."""
    top_docs = "\n".join(f"- {d['snippet']}" for d in retrieved_docs[:2])
    return (
        f"User tier: {user_context['tier']}, region: {user_context['region']}\n"
        f"Question: {user_question}\n"
        f"Context:\n{top_docs}\n"
        "Respond with concise operational guidance."
    )


@mlflow.trace
def call_llm(prompt: str, temperature: float = 0.2) -> dict[str, Any]:
    """Call a Databricks model endpoint, with stub fallback for demo reliability."""
    endpoint = os.getenv(
        "DATABRICKS_MODEL_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct"
    )
    messages = [
        {
            "role": "system",
            "content": "You are a concise assistant focused on practical ML observability guidance.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        client = get_deploy_client("databricks")
        response = client.predict(
            endpoint=endpoint,
            inputs={
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 256,
            },
        )
        choices = response.get("choices") or []
        text = ""
        if choices:
            text = (
                choices[0].get("message", {}).get("content")
                or choices[0].get("text")
                or ""
            )

        usage = response.get("usage") or {}
        return {
            "model": endpoint,
            "temperature": temperature,
            "token_usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
            "text": text.strip() or "No content returned by model endpoint.",
            "source": "databricks_model_serving",
        }
    except Exception as exc:
        # Keep the demo runnable even if endpoint access is not configured.
        time.sleep(0.25)
        return {
            "model": "stub-gpt",
            "temperature": temperature,
            "token_usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 19},
            "text": (
                "Use nested traced functions to capture each stage and include structured "
                "inputs/outputs to improve trace observability."
            ),
            "source": "stub_fallback",
            "warning": f"Model endpoint call failed: {exc}",
        }


@mlflow.trace
def validate_request(user_question: str) -> None:
    """Validate input and optionally trigger a controlled failure case."""
    if not user_question.strip():
        raise ValueError("Question must not be empty.")
    if "force_error" in user_question.lower():
        raise RuntimeError("Forced error for trace failure visibility.")


@mlflow.trace
def run_text_trace_demo(user_question: str, user_id: str) -> dict[str, Any]:
    """Execute the full multi-span text workflow and return a summary."""
    validate_request(user_question)
    context = fetch_user_context(user_id)
    docs = retrieve_knowledge(user_question)
    prompt = build_prompt(user_question, context, docs)
    llm_response = call_llm(prompt, temperature=0.1)
    return {
        "question": user_question,
        "answer": llm_response["text"],
        "supporting_doc_ids": [d["doc_id"] for d in docs],
        "token_usage": llm_response["token_usage"],
        "user_id": user_id,
        "model_source": llm_response.get("source"),
        "model_name": llm_response.get("model"),
        "warning": llm_response.get("warning"),
    }


def main() -> None:
    """Entrypoint: configure destination and run text trace examples."""
    print(mlflow.__version__)
    configure_tracing_destination(
        default_suffix="uc-text-tracing-demo", schema_env_var="UC_SCHEMA_TEXT"
    )

    text_result = run_text_trace_demo(
        user_question="How do I get more detailed MLflow traces?",
        user_id="u-123",
    )
    print("SUCCESS TEXT TRACE RESULT:")
    print(text_result)

    try:
        run_text_trace_demo(
            user_question="force_error: show me failure trace",
            user_id="u-123",
        )
    except Exception as exc:
        print("ERROR TEXT TRACE RESULT:")
        print(f"Caught expected error: {exc}")


if __name__ == "__main__":
    main()
