from pathlib import Path

from maicon.app.run_mission import main
from maicon.reporting.json_builder import JSON_FILENAMES
from maicon.reporting.schema_validator import SchemaValidator


def test_dummy_pipeline_generates_json():
    code = main(["--mission-code", "TEST1234", "--dry-run", "--skip-gemini", "--max-images", "0"])
    assert code == 0
    paths = [Path("data/ai_outbox") / name for name in JSON_FILENAMES]
    for path in paths:
        assert path.exists(), path
    SchemaValidator(Path("configs/schemas")).validate_files(paths)

