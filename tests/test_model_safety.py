from pathlib import Path

import numpy as np
import pytest

from bda_pipeline.app.run_mission import main
from bda_pipeline.detectors.sahi_inference import SahiInferenceEngine


def test_sahi_missing_model_fails_in_operational_mode(tmp_path: Path):
    engine = SahiInferenceEngine(
        task_name="uxo",
        model_path=tmp_path / "missing.pt",
        class_names={0: "uxo"},
        config={},
    )

    with pytest.raises(FileNotFoundError, match="uxo model not found"):
        engine.predict_raw(np.zeros((32, 32, 3), dtype=np.uint8), "input.jpg")


def test_server_send_rejects_explicit_dummy_mode():
    with pytest.raises(ValueError, match="dummy model mode is forbidden"):
        main(["--send", "--allow-dummy-models", "--no-watch"])
