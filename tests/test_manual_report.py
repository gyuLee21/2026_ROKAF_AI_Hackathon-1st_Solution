import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bda_pipeline.app.send_manual_report import main
from bda_pipeline.reporting.manual_report import build_manual_payloads
from bda_pipeline.reporting.schema_validator import SchemaValidator


def _manual_input() -> dict:
    return {
        "mission_code": "AB12CD34",
        "craters": [
            {"zone": "RW-02", "size": "small"},
            {"zone": "TW-A2", "size": "big"},
        ],
        "facilities": {
            "FA-01": "normal",
            "FA-02": "destroy",
            "FA-03": "fire",
            "FA-04": "normal",
            "FA-05": "normal",
            "FA-06": "normal",
        },
        "uxos": [
            {"zone": "RW-07", "type": "cluster"},
            {"zone": "TW-A3", "type": "dumb"},
            {"zone": "RW-01", "type": "missile"},
        ],
        "report": "",
    }


def test_manual_payloads_match_live_dashboard_contract():
    payloads = build_manual_payloads(_manual_input())

    assert payloads["crater_count.json"]["crater_count"] == 1
    assert payloads["runway_status.json"]["runway_status"] == 2400
    assert payloads["uxo_count.json"]["uxo_count"] == 2
    assert payloads["facility_status.json"]["facility_status"][0] == {
        "zone": "FA-01",
        "status": "normal",
    }
    assert payloads["uxo_detect.json"]["uxo_detect"][-1] == {
        "zone": "RW-01",
        "type": "missile",
    }

    validator = SchemaValidator(Path("configs/schemas"))
    for name, payload in payloads.items():
        validator.validate_payload(name, payload)


def test_manual_payloads_reject_duplicate_object_zones():
    data = _manual_input()
    data["uxos"].append({"zone": "RW-07", "type": "dumb"})

    with pytest.raises(ValueError, match="duplicate zones"):
        build_manual_payloads(data)


def test_manual_payloads_reject_invalid_custom_report():
    data = _manual_input()
    data["report"] = "너무 짧은 보고"

    with pytest.raises(ValueError, match="report must be 50-100 characters"):
        build_manual_payloads(data)


def test_manual_cli_writes_and_sends_eight_files(tmp_path: Path):
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(_manual_input()), encoding="utf-8")
    out_dir = tmp_path / "out"

    with patch("bda_pipeline.app.send_manual_report.DashboardClient.send_json_files") as send:
        send.return_value = {
            name: True
            for name in (
                "start.json",
                "crater_detect.json",
                "crater_count.json",
                "runway_status.json",
                "facility_status.json",
                "uxo_detect.json",
                "uxo_count.json",
                "report.json",
            )
        }
        exit_code = main(
            [
                "--input",
                str(input_path),
                "--out-dir",
                str(out_dir),
                "--send",
                "--yes",
            ]
        )

    assert exit_code == 0
    assert len(list(out_dir.glob("*.json"))) == 8
    send.assert_called_once()
    sent_paths = send.call_args.args[0]
    assert [path.name for path in sent_paths][0] == "start.json"
    assert [path.name for path in sent_paths][-1] == "report.json"
