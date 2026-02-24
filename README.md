# MLflow Tracing Demos (Databricks + Unity Catalog)

This project contains two standalone demo scripts for MLflow tracing with Databricks and Unity Catalog:

- `text_trace_demo.py` - multi-span text workflow (success + controlled error)
- `image_trace_demo.py` - image trace workflow with artifact logging

Both demos use shared setup in `uc_tracing_common.py`.

## Architecture / Flow

### Runtime architecture (what runs where)

```mermaid
flowchart TD
    subgraph LOCAL[Your local machine]
        A[text_trace_demo.py / image_trace_demo.py]
        B[uc_tracing_common.py]
        C[MLflow Python client + @mlflow.trace]
        D[Optional PIL image generation]
    end

    subgraph DBX[Databricks workspace control plane]
        E[MLflow experiment metadata]
        F[Trace ingestion API]
        G[Model serving endpoint\nused by text demo]
    end

    subgraph UC[Unity Catalog + SQL warehouse]
        H[UC schema for traces\nUC_SCHEMA_TEXT / UC_SCHEMA_IMAGE]
        I[OTEL tables\nspans / logs / metrics]
    end

    A -->|1. start demo entrypoint| B
    B -->|2. configure tracking + destination\nmlflow.tracing.set_destination| C
    B -->|3. create/get + link experiment\nset_experiment_trace_location| E
    B -->|4. set target UC catalog/schema\nUCSchemaLocation| H
    C -->|5T/6I. send spans and trace payloads\n@mlflow.trace| F
    H -->|6T/7I. persist trace telemetry\nmlflow_experiment_trace_otel_* tables| I
    C -->|5T. predict via serving endpoint\nmlflow.deployments.get_deploy_client| G
    D -->|5I. log generated image artifact\nmlflow.log_image| C
```

Arrow labels explain the action on each connection (for example, "send spans and trace payloads" means local MLflow client calls Databricks trace ingestion APIs).
Ordering note: `T` = text demo branch, `I` = image demo branch.

Coverage in this architecture:

- **Text demo (`text_trace_demo.py`)**
  - Runs locally, emits nested spans via MLflow tracing, and optionally calls a Databricks model endpoint.
  - Writes traces to UC tables in `UC_SCHEMA_TEXT`.
- **Image demo (`image_trace_demo.py`)**
  - Runs locally, generates/logs an image artifact, and emits traced image-processing spans.
  - Writes traces to UC tables in `UC_SCHEMA_IMAGE`.
- **Shared setup (`uc_tracing_common.py`)**
  - Handles env loading, experiment creation/linking, and UC trace destination configuration for both demos.

## Prerequisites

- Python 3.12+
- Databricks CLI installed
- Databricks authentication configured (for example via `databricks auth login` or a configured Databricks profile)
- Unity Catalog permissions for target catalog/schemas
- A SQL warehouse ID for trace UI/query support
- Workspace preview feature enabled for OpenTelemetry tracing in Databricks
- Verify your workspace region is supported for this beta feature (see public docs)

Reference:

- Microsoft Learn: [Store MLflow traces in Unity Catalog](https://learn.microsoft.com/en-in/azure/databricks/mlflow3/genai/tracing/trace-unity-catalog)
- MLflow Python API: [`@mlflow.trace`](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.tracing.html#mlflow.trace)
- MLflow Python API: [`mlflow.tracing.set_destination`](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.tracing.html#mlflow.tracing.set_destination)
- MLflow Python API: [`set_experiment_trace_location`](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.tracing.html#mlflow.tracing.enablement.set_experiment_trace_location)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "mlflow[databricks]>=3.10.0" databricks-sdk python-dotenv pillow
```

## Environment Configuration

Copy the template and edit values:

```bash
cp .env.example .env
```

Required variables in `.env`:

- `MLFLOW_TRACING_SQL_WAREHOUSE_ID` - SQL warehouse ID
- `UC_CATALOG` - Unity Catalog catalog for trace tables
- `UC_SCHEMA_TEXT` - schema used by `text_trace_demo.py`
- `UC_SCHEMA_IMAGE` - schema used by `image_trace_demo.py`

Optional variables:

- `UC_SCHEMA` - fallback schema if demo-specific schema is not set
- `MLFLOW_EXPERIMENT_NAME` - explicit experiment path (for both demos)
- `MLFLOW_HTTP_DEBUG` - `true/false` for low-level HTTP debug logs
- `DATABRICKS_MODEL_ENDPOINT` - model serving endpoint name for real calls in `text_trace_demo.py`

## Run Demos

### Text trace demo

```bash
source .venv/bin/activate
python text_trace_demo.py
```

### Image trace demo

```bash
source .venv/bin/activate
python image_trace_demo.py
```

## What each script does

### `text_trace_demo.py`

- Creates/gets experiment
- Links experiment to UC trace storage
- Sends nested traced spans (success case)
- Sends a controlled error trace (`force_error`)

### `image_trace_demo.py`

- Creates/gets experiment
- Links experiment to UC trace storage
- Logs an image artifact (`images/demo-uc-001.png`)
- Emits a traced image-processing span

## Notes and Troubleshooting

- If you see `No traces recorded` in UI:
  - open the correct experiment used by the script run
  - verify schema exists and you have UC permissions
  - verify logs include `Logging 1 spans to ...`
- If schema is missing, create it in UC and rerun.
- If HTTP debug logs expose sensitive headers, disable with:
  - `MLFLOW_HTTP_DEBUG=false`

