# MLflow Tracing Demos (Databricks + Unity Catalog)

This project contains two standalone demo scripts for MLflow tracing with Databricks and Unity Catalog:

- `text_trace_demo.py` - multi-span text workflow (success + controlled error)
- `image_trace_demo.py` - image trace workflow with artifact logging

Both demos use shared setup in `uc_tracing_common.py`.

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

