import pytest

from bda_pipeline.core.execution_settings import ExecutionSettings


def test_execution_settings_use_yaml_section_as_single_source():
    settings = ExecutionSettings.from_config(
        {
            "execution": {
                "mode": "event",
                "source": "local",
                "watch": True,
                "send": True,
                "max_images": 0,
                "latest_only": False,
                "poll_sec": 1.5,
                "skip_gemini": True,
                "skip_validation": False,
                "debug": True,
            }
        }
    )

    assert settings.event_mode
    assert settings.watch
    assert settings.send
    assert settings.max_images == 0
    assert not settings.latest_only
    assert settings.poll_sec == 1.5
    assert settings.skip_gemini
    assert settings.debug


def test_cli_style_overrides_take_priority_without_mutating_base():
    base = ExecutionSettings(mode="event", watch=True, send=True, max_images=0)

    overridden = base.with_overrides(mode="batch", watch=False, send=False, max_images=2)

    assert base.event_mode
    assert base.send
    assert not overridden.event_mode
    assert not overridden.watch
    assert not overridden.send
    assert overridden.max_images == 2


def test_legacy_execution_config_is_still_supported():
    settings = ExecutionSettings.from_config(
        {
            "server": {"send_enabled": True},
            "pipeline": {
                "source": "adb",
                "max_images": 4,
                "process_latest_only": False,
            },
            "event_pipeline": {
                "enabled": True,
                "watch": True,
                "max_images": 8,
                "poll_sec": 3,
            },
        }
    )

    assert settings.event_mode
    assert settings.source == "adb"
    assert settings.watch
    assert settings.send
    assert settings.max_images == 8
    assert settings.poll_sec == 3


def test_watch_is_rejected_in_batch_mode():
    with pytest.raises(ValueError, match="watch requires"):
        ExecutionSettings.from_config({"execution": {"mode": "batch", "watch": True}})
