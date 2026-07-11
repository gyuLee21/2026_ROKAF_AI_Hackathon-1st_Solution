"""YOLO training pipeline for task-specific BDA models."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bda_pipeline.core.config_loader import load_yaml


SUPPORTED_TASKS = ("overview_damage", "uxo", "facility_closeup")


@dataclass(frozen=True)
class TrainingJob:
    task: str
    data_path: Path
    output_model: Path
    pretrained: str
    epochs: int
    imgsz: int
    batch: int
    workers: int
    patience: int
    device: str
    project_dir: Path
    run_name: str
    exist_ok: bool
    seed: int


@dataclass(frozen=True)
class TrainingResult:
    task: str
    data_path: Path
    output_model: Path
    run_dir: Path | None
    best_model: Path | None
    trained: bool


class YoloTrainingPipeline:
    def __init__(self, config_path: str | Path = "configs/training.yaml"):
        self.config_path = Path(config_path)
        self.config = load_yaml(self.config_path)
        class_map_path = self.config.get("training", {}).get("class_map", "configs/class_map.yaml")
        self.class_map_path = Path(class_map_path)
        self.class_map = load_yaml(self.class_map_path)

    def task_names(self) -> list[str]:
        configured = self.config.get("tasks", {})
        return [task for task in SUPPORTED_TASKS if task in configured]

    def build_job(
        self,
        task: str,
        data_path: str | Path | None = None,
        dataset_root: str | Path | None = None,
        output_model: str | Path | None = None,
        epochs: int | None = None,
        imgsz: int | None = None,
        batch: int | None = None,
        device: str | None = None,
        pretrained: str | None = None,
        workers: int | None = None,
        patience: int | None = None,
    ) -> TrainingJob:
        if task not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task '{task}'. Expected one of: {', '.join(SUPPORTED_TASKS)}")

        defaults = self.config.get("training", {})
        task_cfg: dict[str, Any] = self.config.get("tasks", {}).get(task, {})
        if not task_cfg:
            raise ValueError(f"Task '{task}' is not configured in {self.config_path}")

        if data_path is None and dataset_root is not None:
            data_path = Path(dataset_root) / task / "data.yaml"

        return TrainingJob(
            task=task,
            data_path=Path(data_path or task_cfg["data"]),
            output_model=Path(output_model or task_cfg["output_model"]),
            pretrained=str(pretrained or task_cfg.get("pretrained") or defaults.get("default_pretrained", "yolov8n.pt")),
            epochs=int(epochs or task_cfg.get("epochs", 50)),
            imgsz=int(imgsz or task_cfg.get("imgsz", 640)),
            batch=int(batch or task_cfg.get("batch", 8)),
            workers=int(workers or task_cfg.get("workers", defaults.get("workers", 4))),
            patience=int(patience or task_cfg.get("patience", 20)),
            device=str(device or defaults.get("device", "auto")),
            project_dir=Path(defaults.get("project_dir", "runs/training")),
            run_name=f"{task}_train",
            exist_ok=bool(defaults.get("exist_ok", True)),
            seed=int(defaults.get("seed", 42)),
        )

    def validate_job(self, job: TrainingJob, require_dataset: bool = True) -> None:
        if require_dataset and not job.data_path.exists():
            raise FileNotFoundError(
                f"{job.task} dataset YAML not found: {job.data_path}. "
                "Expected a YOLO data.yaml with train/val paths and class names."
            )
        if require_dataset:
            dataset_config = load_yaml(job.data_path)
            missing = [key for key in ("train", "val", "names") if key not in dataset_config]
            if missing:
                raise ValueError(
                    f"{job.task} dataset YAML is missing required YOLO keys: {', '.join(missing)}. "
                    f"File: {job.data_path}"
                )
            self._validate_class_names(job.task, dataset_config["names"], job.data_path)
        job.output_model.parent.mkdir(parents=True, exist_ok=True)
        job.project_dir.mkdir(parents=True, exist_ok=True)

    def _validate_class_names(self, task: str, dataset_names: Any, data_path: Path) -> None:
        expected_classes = self.class_map.get(task, {}).get("classes")
        if not expected_classes:
            raise ValueError(
                f"Runtime class mapping is missing for task '{task}': {self.class_map_path}"
            )
        expected = self._ordered_class_names(expected_classes, f"{self.class_map_path}:{task}")
        actual = self._ordered_class_names(dataset_names, f"{data_path}:names")
        if actual != expected:
            raise ValueError(
                f"{task} dataset class order does not match runtime mapping. "
                f"expected={expected}, actual={actual}, data={data_path}, class_map={self.class_map_path}"
            )

    @staticmethod
    def _ordered_class_names(value: Any, source: str) -> list[str]:
        if isinstance(value, list):
            return [str(name) for name in value]
        if isinstance(value, dict):
            try:
                indexed = {int(key): str(name) for key, name in value.items()}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"class IDs must be integers: {source}") from exc
            expected_ids = list(range(len(indexed)))
            if sorted(indexed) != expected_ids:
                raise ValueError(
                    f"class IDs must be contiguous from 0 in {source}: found={sorted(indexed)}"
                )
            return [indexed[index] for index in expected_ids]
        raise ValueError(f"class names must be a list or ID-to-name mapping: {source}")

    def train(self, job: TrainingJob, dry_run: bool = False, require_dataset: bool = True) -> TrainingResult:
        self.validate_job(job, require_dataset=require_dataset)
        if dry_run:
            return TrainingResult(
                task=job.task,
                data_path=job.data_path,
                output_model=job.output_model,
                run_dir=None,
                best_model=None,
                trained=False,
            )

        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError("ultralytics is required for training. Run: python -m pip install -r requirements.txt") from exc

        model = YOLO(job.pretrained)
        train_kwargs: dict[str, Any] = {
            "data": str(job.data_path),
            "epochs": job.epochs,
            "imgsz": job.imgsz,
            "batch": job.batch,
            "workers": job.workers,
            "patience": job.patience,
            "project": str(job.project_dir),
            "name": job.run_name,
            "exist_ok": job.exist_ok,
            "seed": job.seed,
        }
        if job.device.lower() != "auto":
            train_kwargs["device"] = job.device

        results = model.train(**train_kwargs)
        run_dir = Path(getattr(results, "save_dir", job.project_dir / job.run_name))
        best_model = run_dir / "weights" / "best.pt"
        if not best_model.exists():
            raise FileNotFoundError(f"Training completed but best.pt was not found: {best_model}")

        job.output_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model, job.output_model)
        return TrainingResult(
            task=job.task,
            data_path=job.data_path,
            output_model=job.output_model,
            run_dir=run_dir,
            best_model=best_model,
            trained=True,
        )
