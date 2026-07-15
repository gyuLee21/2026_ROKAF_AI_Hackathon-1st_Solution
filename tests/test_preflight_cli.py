from types import SimpleNamespace

from bda_pipeline.app import preflight


def test_preflight_cli_loads_dotenv_before_checks(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(preflight, "_load_dotenv", lambda: calls.append("dotenv"))
    monkeypatch.setattr(
        preflight,
        "load_all_configs",
        lambda _path: {"mission": {"mission_code": "TEST1234"}, "gemini": {"enabled": False}},
    )
    monkeypatch.setattr(
        preflight,
        "run_preflight",
        lambda *_args, **_kwargs: SimpleNamespace(
            ok=True,
            checks=[],
            warnings=[],
            errors=[],
            to_dict=lambda: {"ok": True, "checks": [], "warnings": [], "errors": []},
        ),
    )

    assert preflight.main(["--json"]) == 0
    assert calls == ["dotenv"]
    assert '"ok": true' in capsys.readouterr().out
