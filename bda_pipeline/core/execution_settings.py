"""Resolve mission runtime settings from YAML with optional CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal


ExecutionMode = Literal["batch", "event"]
ImageSource = Literal["local", "adb"]


@dataclass(frozen=True)
class ExecutionSettings:
    mode: ExecutionMode = "batch"
    source: ImageSource = "local"
    watch: bool = False
    send: bool = False
    max_images: int = 3
    latest_only: bool = True
    poll_sec: float = 2.0
    skip_gemini: bool = False
    skip_validation: bool = False
    debug: bool = False

    @property
    def event_mode(self) -> bool:
        return self.mode == "event"

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ExecutionSettings":
        execution = config.get("execution")
        if isinstance(execution, dict):
            settings = cls(
                mode=str(execution.get("mode", "batch")),
                source=str(execution.get("source", "local")),
                watch=bool(execution.get("watch", False)),
                send=bool(execution.get("send", False)),
                max_images=int(execution.get("max_images", 3)),
                latest_only=bool(execution.get("latest_only", True)),
                poll_sec=float(execution.get("poll_sec", 2.0)),
                skip_gemini=bool(execution.get("skip_gemini", False)),
                skip_validation=bool(execution.get("skip_validation", False)),
                debug=bool(execution.get("debug", False)),
            )
        else:
            settings = cls._from_legacy_config(config)
        settings.validate()
        return settings

    @classmethod
    def _from_legacy_config(cls, config: dict[str, Any]) -> "ExecutionSettings":
        server = config.get("server", {})
        pipeline = config.get("pipeline", {})
        event = config.get("event_pipeline", {})
        event_enabled = bool(event.get("enabled", False))
        return cls(
            mode="event" if event_enabled else "batch",
            source=str(pipeline.get("source", "local")),
            watch=bool(event.get("watch", False)) if event_enabled else False,
            send=bool(server.get("send_enabled", False)),
            max_images=int(event.get("max_images", 20) if event_enabled else pipeline.get("max_images", 3)),
            latest_only=bool(pipeline.get("process_latest_only", True)),
            poll_sec=float(event.get("poll_sec", 2.0)),
        )

    def with_overrides(
        self,
        *,
        mode: str | None = None,
        source: str | None = None,
        watch: bool | None = None,
        send: bool | None = None,
        max_images: int | None = None,
        latest_only: bool | None = None,
        poll_sec: float | None = None,
        skip_gemini: bool | None = None,
        skip_validation: bool | None = None,
        debug: bool | None = None,
    ) -> "ExecutionSettings":
        values = {
            "mode": mode,
            "source": source,
            "watch": watch,
            "send": send,
            "max_images": max_images,
            "latest_only": latest_only,
            "poll_sec": poll_sec,
            "skip_gemini": skip_gemini,
            "skip_validation": skip_validation,
            "debug": debug,
        }
        settings = replace(self, **{key: value for key, value in values.items() if value is not None})
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.mode not in {"batch", "event"}:
            raise ValueError("execution.mode must be 'batch' or 'event'")
        if self.source not in {"local", "adb"}:
            raise ValueError("execution.source must be 'local' or 'adb'")
        if self.max_images < 0:
            raise ValueError("execution.max_images must not be negative")
        if self.poll_sec <= 0:
            raise ValueError("execution.poll_sec must be greater than 0")
        if self.watch and not self.event_mode:
            raise ValueError("execution.watch requires execution.mode: event")
