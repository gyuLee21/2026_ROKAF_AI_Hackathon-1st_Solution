from pathlib import Path

from bda_pipeline.core.config_loader import load_all_configs
from bda_pipeline.core.runtime_preflight import run_preflight


def _ready_config(tmp_path: Path) -> dict:
    config = load_all_configs("configs/mission.yaml")
    config["mission"]["mission_code"] = "AB12CD34"
    for name, model_cfg in config["model_paths"]["models"].items():
        model_path = tmp_path / "models" / name / "best.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(b"placeholder weights")
        model_cfg["path"] = str(model_path)
    return config


def test_default_mission_uses_real_low_alt_hazards_model():
    config = load_all_configs("configs/mission.yaml")

    assert config["event_pipeline"]["low_alt_hazards_mode"] == "real"
    assert config["model_paths"]["models"]["low_alt_hazards"]["path"] == (
        "models/low_alt_hazards/best.pt"
    )
    assert config["model_paths"]["models"]["overview_hazards"]["path"] == (
        "models/overview_hazards/best.pt"
    )
    assert config["class_map"]["overview_hazards"]["classes"] == {
        0: "cluster",
        1: "dumb",
        2: "missile",
        3: "crater_small",
        4: "crater_medium",
        5: "crater_big",
    }
    assert config["class_map"]["low_alt_hazards"]["classes"] == {
        0: "cluster",
        1: "dumb",
        2: "missile",
        3: "crater_small",
        4: "crater_medium",
        5: "crater_big",
    }


def test_preflight_accepts_complete_configuration_without_environment_probe(tmp_path: Path):
    report = run_preflight(
        _ready_config(tmp_path),
        root=Path.cwd(),
        check_environment=False,
    )

    assert report.ok, report.errors
    assert "eight_json_contracts" in report.checks
    assert "eight_sample_json_files" in report.checks
    assert "model_files" in report.checks
    assert "raw_image_preprocessing" in report.checks


def test_preflight_rejects_placeholder_code_and_noncanonical_wire_value(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["mission"]["mission_code"] = "TEST1234"
    config["wire_format"]["values"]["uxo_type"]["missile"] = "invalid_type"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("TEST1234" in error for error in report.errors)
    assert any("must be exactly 'missile'" in error for error in report.errors)


def test_preflight_rejects_non_mission_post_endpoint(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["server"]["dashboard_json_url"] = "http://192.168.250.2:8080/dashboard_json"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("must resolve to /<MISSION_CODE>" in error for error in report.errors)


def test_preflight_rejects_invalid_model_precision(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["model_paths"]["models"]["low_alt_hazards"]["precision"] = "int4"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("invalid inference precision for low_alt_hazards" in error for error in report.errors)


def test_preflight_dummy_mode_does_not_require_low_alt_weights(tmp_path: Path):
    config = _ready_config(tmp_path)
    low_alt_path = Path(config["model_paths"]["models"]["low_alt_hazards"]["path"])
    low_alt_path.unlink()
    config["event_pipeline"]["low_alt_hazards_mode"] = "dummy"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert report.ok, report.errors


def test_preflight_rejects_invalid_dummy_hazard_configuration(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["low_alt_hazards_mode"] = "dummy"
    config["event_pipeline"]["dummy_low_alt_hazards"] = {
        "uxo_type": "unknown",
        "crater_class": "crater_huge",
        "confidence": "not-a-number",
    }

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert "dummy_low_alt_hazards.uxo_type is invalid" in report.errors
    assert "dummy_low_alt_hazards.crater_class is invalid" in report.errors
    assert any("dummy_low_alt_hazards.confidence" in error for error in report.errors)


def test_preflight_rejects_unknown_facility_building_selection_policy(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["facility_closeup"]["selection_policy"] = "largest"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert "facility_closeup.selection_policy must be center_nearest" in report.errors


def test_preflight_rejects_invalid_class_threshold(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["model_paths"]["models"]["low_alt_hazards"]["class_thresholds"]["missile"] = 1.1

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("invalid class_thresholds for low_alt_hazards" in error for error in report.errors)


def test_preflight_rejects_unknown_class_threshold_label(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["model_paths"]["models"]["overview_fire"]["class_thresholds"]["smoke"] = 0.9

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("unsupported labels" in error and "smoke" in error for error in report.errors)


def test_preflight_rejects_missing_overview_class_threshold_and_invalid_roi(tmp_path: Path):
    config = _ready_config(tmp_path)
    del config["model_paths"]["models"]["overview_fire"]["class_thresholds"]["nonfire"]
    config["event_pipeline"]["overview_fire"]["roi_overrides"] = {
        "FA-01": [-1, 0, 79, 80]
    }

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("missing labels" in error and "nonfire" in error for error in report.errors)
    assert any("outside the field" in error for error in report.errors)


def test_preflight_requires_outer_aruco_corner_map_boundary(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["overview"]["use_marker_corners"] = False

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("use_marker_corners must be true" in error for error in report.errors)


def test_preflight_rejects_recovery_threshold_equal_to_full_overview(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["overview"]["sift_recovery_min_expected_markers"] = 4

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("recovery marker counts" in error for error in report.errors)


def test_preflight_requires_two_marker_overview_recovery_policy(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["overview"]["sift_recovery_min_expected_markers"] = 3

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("must be exactly 2" in error for error in report.errors)


def test_preflight_rejects_missing_permanent_overview_reference(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["event_pipeline"]["overview"]["reference_image"] = str(
        tmp_path / "missing-reference.jpg"
    )

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("overview reference image not found" in error for error in report.errors)


def test_preflight_requires_gemini_api_key_when_gemini_is_mandatory(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    report = run_preflight(
        _ready_config(tmp_path),
        root=Path.cwd(),
        check_environment=False,
        require_gemini=True,
    )

    assert not report.ok
    assert "GEMINI_API_KEY is required when Gemini reporting is enabled" in report.errors


def test_preflight_rejects_unknown_deadline_policy(tmp_path: Path):
    config = _ready_config(tmp_path)
    config["execution"]["deadline_policy"] = "guess_from_clock"

    report = run_preflight(config, root=Path.cwd(), check_environment=False)

    assert not report.ok
    assert any("deadline_policy" in error for error in report.errors)
