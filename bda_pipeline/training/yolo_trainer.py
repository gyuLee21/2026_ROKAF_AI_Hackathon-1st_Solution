"""YOLO training pipeline for task-specific BDA models."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from bda_pipeline.core.config_loader import load_yaml


SUPPORTED_TASKS = (
    "overview_fire",
    "overview_fire_binary",
    "overview_damage",
    "low_alt_hazards",
    "facility_building",
    "facility_condition",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class TrainingJob:
    task: str
    task_type: str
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
    augmentations: dict[str, Any]


@dataclass(frozen=True)
class TrainingResult:
    task: str
    data_path: Path
    output_model: Path
    run_dir: Path | None
    best_model: Path | None
    trained: bool
    validation_mode: str = "holdout"
    selection_metric: str = "validation_fitness"
    completed_epochs: int | None = None


def _build_train_only_classification_trainer():
    """Build an Ultralytics trainer that selects checkpoints by epoch train loss."""
    from ultralytics.data.augment import classify_transforms
    from ultralytics.models.yolo.classify.train import ClassificationTrainer
    from ultralytics.utils import LOCAL_RANK
    from ultralytics.utils.torch_utils import is_parallel, strip_optimizer

    class _TrainOnlyValidator:
        def __init__(self) -> None:
            self.metrics = SimpleNamespace(keys=[])
            self.args = SimpleNamespace(plots=False, compile=False)

        def __call__(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            return {}

    class TrainOnlyClassificationTrainer(ClassificationTrainer):
        def _build_train_pipeline(self) -> None:
            batch_size = self.batch_size // max(self.world_size, 1)
            self.train_loader = self.get_dataloader(
                self.data["train"], batch_size=batch_size, rank=LOCAL_RANK, mode="train"
            )
            inference_model = self.model.module if is_parallel(self.model) else self.model
            inference_model.transforms = classify_transforms(size=self.args.imgsz)
            self.test_loader = None
            self.accumulate = max(round(self.args.nbs / self.batch_size), 1)
            weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs
            iterations = math.ceil(
                len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)
            ) * self.epochs
            self.optimizer = self.build_optimizer(
                model=self.model,
                name=self.args.optimizer,
                lr=self.args.lr0,
                momentum=self.args.momentum,
                decay=weight_decay,
                iterations=iterations,
            )
            self._setup_scheduler()

        def get_validator(self) -> _TrainOnlyValidator:
            self.loss_names = ["loss"]
            return _TrainOnlyValidator()

        def validate(self) -> tuple[dict[str, float], float]:
            train_loss = float(self.tloss.detach().float().mean().cpu())
            fitness = -train_loss
            if self.best_fitness is None or self.epoch == self.start_epoch or self.best_fitness < fitness:
                self.best_fitness = fitness
            return {}, fitness

        def final_eval(self) -> None:
            last_checkpoint = strip_optimizer(self.last) if self.last.exists() else {}
            if self.best.exists():
                strip_optimizer(
                    self.best,
                    updates={"train_results": last_checkpoint.get("train_results")},
                )

    return TrainOnlyClassificationTrainer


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
            task_type = str(task_cfg.get("task_type", "detect")).strip().lower()
            task_root = Path(dataset_root) / task
            data_path = task_root if task_type == "classify" else task_root / "data.yaml"

        return TrainingJob(
            task=task,
            task_type=str(task_cfg.get("task_type", "detect")).strip().lower(),
            data_path=Path(data_path or task_cfg["data"]),
            output_model=Path(output_model or task_cfg["output_model"]),
            pretrained=str(pretrained or task_cfg.get("pretrained") or defaults.get("default_pretrained", "yolov8n.pt")),
            epochs=int(epochs or task_cfg.get("epochs", 50)),
            imgsz=int(imgsz or task_cfg.get("imgsz", 640)),
            batch=int(batch or task_cfg.get("batch", 8)),
            workers=int(workers or task_cfg.get("workers", defaults.get("workers", 4))),
            patience=int(task_cfg.get("patience", 20) if patience is None else patience),
            device=str(device or defaults.get("device", "auto")),
            project_dir=Path(defaults.get("project_dir", "runs/training")),
            run_name=f"{task}_train",
            exist_ok=bool(defaults.get("exist_ok", True)),
            seed=int(defaults.get("seed", 42)),
            augmentations=dict(task_cfg.get("augmentations", {})),
        )

    def validate_job(self, job: TrainingJob, require_dataset: bool = True) -> None:
        if job.task_type not in {"detect", "classify"}:
            raise ValueError(f"Unsupported task_type '{job.task_type}' for {job.task}")
        if require_dataset and not job.data_path.exists():
            expected = "classification dataset root" if job.task_type == "classify" else "YOLO data.yaml"
            raise FileNotFoundError(f"{job.task} {expected} not found: {job.data_path}")
        if require_dataset:
            if job.task_type == "classify":
                self._validate_classification_dataset(job)
            else:
                self._validate_detection_dataset(job)
        job.output_model.parent.mkdir(parents=True, exist_ok=True)
        job.project_dir.mkdir(parents=True, exist_ok=True)

    def _validate_detection_dataset(self, job: TrainingJob) -> None:
        if not job.data_path.is_file():
            raise FileNotFoundError(f"{job.task} YOLO data.yaml not found: {job.data_path}")
        dataset_config = load_yaml(job.data_path)
        missing = [key for key in ("train", "val", "names") if key not in dataset_config]
        if missing:
            raise ValueError(
                f"{job.task} dataset YAML is missing required YOLO keys: {', '.join(missing)}. "
                f"File: {job.data_path}"
            )
        self._validate_class_names(job.task, dataset_config["names"], job.data_path)

    def _validate_classification_dataset(self, job: TrainingJob) -> None:
        if not job.data_path.is_dir():
            raise FileNotFoundError(f"{job.task} classification dataset root not found: {job.data_path}")
        expected = self._ordered_class_names(
            self.class_map.get(job.task, {}).get("classes", {}),
            f"{self.class_map_path}:{job.task}",
        )
        splits = ["train"]
        if (job.data_path / "val").is_dir():
            splits.append("val")
        for split in splits:
            split_dir = job.data_path / split
            if not split_dir.is_dir():
                raise FileNotFoundError(f"{job.task} classification split not found: {split_dir}")
            actual = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
            if actual != expected:
                raise ValueError(
                    f"{job.task} classification class order does not match runtime mapping. "
                    f"expected={expected}, actual={actual}, split={split_dir}"
                )
            for class_name in expected:
                class_dir = split_dir / class_name
                if not any(
                    path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                    for path in class_dir.rglob("*")
                ):
                    raise ValueError(
                        f"{job.task} has no supported images for {split}/{class_name}: {class_dir}"
                    )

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
        train_only = job.task_type == "classify" and not (job.data_path / "val").is_dir()
        validation_mode = "train_only" if train_only else "holdout"
        select_by_train_loss = train_only and job.patience > 0
        selection_metric = (
            "train_loss"
            if select_by_train_loss
            else "last_epoch"
            if train_only
            else "validation_fitness"
        )
        if dry_run:
            return TrainingResult(
                task=job.task,
                data_path=job.data_path,
                output_model=job.output_model,
                run_dir=None,
                best_model=None,
                trained=False,
                validation_mode=validation_mode,
                selection_metric=selection_metric,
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
            "project": str(job.project_dir.resolve()),
            "name": job.run_name,
            "exist_ok": job.exist_ok,
            "seed": job.seed,
        }
        train_kwargs.update(job.augmentations)
        if job.device.lower() != "auto":
            train_kwargs["device"] = job.device

        trainer = _build_train_only_classification_trainer() if train_only else None
        if train_only:
            # With patience=0, only the final epoch calls the loss hook and becomes best.pt.
            train_kwargs["val"] = select_by_train_loss
            train_kwargs["plots"] = False
        results = model.train(trainer=trainer, **train_kwargs)
        run_dir = Path(model.trainer.save_dir)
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
            validation_mode=validation_mode,
            selection_metric=selection_metric,
            completed_epochs=int(model.trainer.epoch) + 1,
        )
