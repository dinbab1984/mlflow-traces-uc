"""Standalone image-tracing demo that logs a generated image artifact."""

import mlflow
from PIL import Image, ImageDraw

from uc_tracing_common import configure_tracing_destination


@mlflow.trace
def run_image_trace_demo(image_id: str) -> dict[str, str]:
    """Generate an image, log it to MLflow artifacts, and return metadata."""
    img = Image.new("RGB", (128, 128), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([32, 32, 96, 96], outline="red", width=3)
    draw.text((10, 10), f"ID={image_id}", fill="black")

    artifact_file = f"images/{image_id}.png"
    mlflow.log_image(img, artifact_file=artifact_file)
    return {
        "image_id": image_id,
        "prediction": "cat",
        "image_artifact_path": artifact_file,
    }


def main() -> None:
    """Entrypoint: configure destination and run image trace example."""
    print(mlflow.__version__)
    configure_tracing_destination(
        default_suffix="uc-image-tracing-demo", schema_env_var="UC_SCHEMA_IMAGE"
    )

    with mlflow.start_run(run_name="uc_trace_with_image_demo"):
        image_result = run_image_trace_demo("demo-uc-001")
        print("SUCCESS IMAGE TRACE RESULT:")
        print(image_result)

    print("Done.")
    print("Run: check the MLflow experiment UI for 'uc_trace_with_image_demo'.")
    print("Image: under Artifacts -> images/demo-uc-001.png.")
    print("Trace: in the Traces tab of the same experiment.")


if __name__ == "__main__":
    main()
