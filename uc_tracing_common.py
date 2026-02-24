"""Shared MLflow + UC tracing setup helpers for local demo scripts."""

import http.client as http_client
import logging
import os
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import UCSchemaLocation
from mlflow.tracing.enablement import set_experiment_trace_location


def _is_truthy_env(var_name: str, default: str = "false") -> bool:
    """Return True when an env var is set to a truthy value."""
    return os.getenv(var_name, default).strip().lower() in {"1", "true", "yes", "on"}


def load_env_file() -> None:
    """Load variables from .env (without overriding existing env vars)."""
    env_file = Path(".env")
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ImportError(
            "Found .env file but python-dotenv is not installed. "
            "Install it with: pip install python-dotenv"
        ) from exc
    load_dotenv(dotenv_path=env_file, override=False)


def resolve_experiment_name(default_suffix: str) -> str:
    """Resolve experiment path from override env or current Databricks user."""
    if env_path := os.getenv("MLFLOW_EXPERIMENT_NAME"):
        return env_path
    current_user = WorkspaceClient().current_user.me().user_name
    return f"/Users/{current_user}/{default_suffix}"


def configure_tracing_destination(
    default_suffix: str, schema_env_var: str = "UC_SCHEMA"
) -> str:
    """Configure Databricks tracking, UC trace destination, and experiment."""
    mlflow.set_tracking_uri("databricks")
    os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"

    logging.getLogger("mlflow").setLevel(logging.DEBUG)
    if _is_truthy_env("MLFLOW_HTTP_DEBUG"):
        logging.getLogger("urllib3").setLevel(logging.DEBUG)
        logging.getLogger("urllib3").propagate = True
        http_client.HTTPConnection.debuglevel = 1

    load_env_file()

    sql_warehouse_id = os.getenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID")
    if not sql_warehouse_id:
        raise ValueError(
            "Set MLFLOW_TRACING_SQL_WAREHOUSE_ID in your environment or .env."
        )
    os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = sql_warehouse_id

    catalog_name = os.getenv("UC_CATALOG")
    schema_name = os.getenv(schema_env_var) or os.getenv("UC_SCHEMA")
    if not catalog_name or not schema_name:
        raise ValueError(
            f"Set UC_CATALOG and {schema_env_var} (or UC_SCHEMA fallback) in your environment or .env."
        )

    experiment_name = resolve_experiment_name(default_suffix=default_suffix)
    if experiment := mlflow.get_experiment_by_name(experiment_name):
        experiment_id = experiment.experiment_id
    else:
        experiment_id = mlflow.create_experiment(name=experiment_name)
    mlflow.set_experiment(experiment_id=experiment_id)

    result = set_experiment_trace_location(
        location=UCSchemaLocation(catalog_name=catalog_name, schema_name=schema_name),
        experiment_id=experiment_id,
    )
    mlflow.tracing.set_destination(
        UCSchemaLocation(catalog_name=catalog_name, schema_name=schema_name)
    )

    print(f"Experiment ID: {experiment_id}")
    print(result.full_otel_spans_table_name)
    return experiment_id
