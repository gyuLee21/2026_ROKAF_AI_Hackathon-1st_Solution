from pathlib import Path

from bda_pipeline.app.run_mission import main
from bda_pipeline.reporting.json_builder import JSON_FILENAMES
from bda_pipeline.reporting.schema_validator import SchemaValidator


def test_dummy_pipeline_generates_json():
    code = main(
        [
            "--mission-code",
            "TEST1234",
            "--batch-mode",
            "--no-watch",
            "--dry-run",
            "--skip-gemini",
            "--max-images",
            "0",
            "--allow-dummy-models",
        ]
    )
    assert code == 0
    paths = [Path("data/ai_outbox") / name for name in JSON_FILENAMES]
    for path in paths:
        assert path.exists(), path
    SchemaValidator(Path("configs/schemas")).validate_files(paths)
