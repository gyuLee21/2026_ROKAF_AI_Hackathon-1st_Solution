import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from bda_pipeline.training.yolo_trainer import YoloTrainingPipeline


@pytest.mark.parametrize(
    ("task", "pretrained", "task_type"),
    (
        ("overview_fire", "models/pretrained/yolo26n-cls.pt", "classify"),
        ("overview_fire_binary", "models/pretrained/yolo26n-cls.pt", "classify"),
        ("low_alt_hazards", "models/pretrained/yolo26m.pt", "detect"),
        ("facility_building", "models/pretrained/yolo26n.pt", "detect"),
        ("facility_condition", "models/pretrained/yolo26n-cls.pt", "classify"),
    ),
)
def test_training_tasks_use_local_pretrained_weights(task, pretrained, task_type):
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job(task)

    assert job.pretrained == pretrained
    assert job.task_type == task_type


def test_training_pipeline_builds_task_jobs_without_dataset_check():
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_fire")

    assert job.task == "overview_fire"
    assert job.data_path == Path("data/datasets/overview_fire")
    assert job.output_model == Path("models/overview_fire/best.pt")
    assert job.task_type == "classify"

    result = pipeline.train(job, dry_run=True, require_dataset=False)
    assert result.trained is False
    assert result.output_model == Path("models/overview_fire/best.pt")


def test_training_rejects_dataset_class_order_mismatch(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "names: [cluster, dumb, missile, crater_big, crater_medium, crater_small]\n",
        encoding="utf-8",
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("low_alt_hazards", data_path=data_yaml)

    with pytest.raises(ValueError, match="dataset class order does not match"):
        pipeline.validate_job(job)


def test_training_accepts_dataset_class_order_matching_runtime(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "names: [cluster, dumb, missile, crater_small, crater_medium, crater_big]\n",
        encoding="utf-8",
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("low_alt_hazards", data_path=data_yaml)

    pipeline.validate_job(job)


def _write_classification_dataset(root: Path, classes: tuple[str, ...]) -> None:
    for split in ("train", "val"):
        for class_name in classes:
            class_dir = root / split / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            (class_dir / f"{split}_{class_name}.jpg").write_bytes(b"test-image-placeholder")


def _write_train_only_classification_dataset(root: Path, classes: tuple[str, ...]) -> None:
    for class_name in classes:
        class_dir = root / "train" / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        (class_dir / f"train_{class_name}.jpg").write_bytes(b"test-image-placeholder")


def test_facility_condition_uses_classification_dataset_contract(tmp_path):
    _write_classification_dataset(tmp_path, ("damage", "normal"))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("facility_condition", data_path=tmp_path)

    pipeline.validate_job(job)

    assert job.task_type == "classify"
    assert job.pretrained == "models/pretrained/yolo26n-cls.pt"
    assert job.imgsz == 512
    assert job.output_model == Path("models/facility_condition/best.pt")


def test_overview_fire_uses_classification_dataset_contract(tmp_path):
    _write_classification_dataset(tmp_path, ("fire1", "fire2", "nonfire"))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_fire", data_path=tmp_path)

    pipeline.validate_job(job)

    assert job.task_type == "classify"
    assert job.pretrained == "models/pretrained/yolo26n-cls.pt"
    assert job.imgsz == 512
    assert job.output_model == Path("models/overview_fire/best.pt")


def test_overview_fire_accepts_train_only_classification_dataset(tmp_path):
    _write_train_only_classification_dataset(tmp_path, ("fire1", "fire2", "nonfire"))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_fire", data_path=tmp_path)

    result = pipeline.train(job, dry_run=True)

    assert result.validation_mode == "train_only"
    assert result.selection_metric == "train_loss"
    assert result.completed_epochs is None


def test_overview_fire_binary_uses_binary_classification_contract(tmp_path):
    _write_classification_dataset(tmp_path, ("fire", "nonfire"))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_fire_binary", data_path=tmp_path)

    pipeline.validate_job(job)

    assert job.task_type == "classify"
    assert job.epochs == 50
    assert job.augmentations["degrees"] == 180.0
    assert job.augmentations["erasing"] == 0.35


def test_train_only_trainer_uses_lowest_training_loss_as_fitness():
    torch = pytest.importorskip("torch")
    from bda_pipeline.training.yolo_trainer import _build_train_only_classification_trainer

    trainer_type = _build_train_only_classification_trainer()
    trainer = trainer_type.__new__(trainer_type)
    trainer.start_epoch = 0
    trainer.epoch = 0
    trainer.best_fitness = 0.0
    trainer.tloss = torch.tensor(0.6)

    metrics, fitness = trainer.validate()
    trainer.epoch = 1
    trainer.tloss = torch.tensor(0.4)
    _, improved_fitness = trainer.validate()

    assert metrics == {}
    assert fitness == pytest.approx(-0.6)
    assert improved_fitness == pytest.approx(-0.4)
    assert trainer.best_fitness == pytest.approx(-0.4)


def test_train_only_trainer_accepts_missing_fitness_on_final_only_validation():
    torch = pytest.importorskip("torch")
    from bda_pipeline.training.yolo_trainer import _build_train_only_classification_trainer

    trainer_type = _build_train_only_classification_trainer()
    trainer = trainer_type.__new__(trainer_type)
    trainer.start_epoch = 0
    trainer.epoch = 19
    trainer.best_fitness = None
    trainer.tloss = torch.tensor(0.02)

    _, fitness = trainer.validate()

    assert fitness == pytest.approx(-0.02)
    assert trainer.best_fitness == pytest.approx(-0.02)


def test_train_only_training_uses_absolute_project_and_reports_mode(tmp_path, monkeypatch):
    import bda_pipeline.training.yolo_trainer as trainer_module

    data_path = tmp_path / "data"
    project_dir = tmp_path / "runs"
    output_model = tmp_path / "deployed" / "best.pt"
    _write_train_only_classification_dataset(data_path, ("fire1", "fire2", "nonfire"))
    captured: dict[str, object] = {}

    class FakeYOLO:
        def __init__(self, pretrained):
            captured["pretrained"] = pretrained

        def train(self, trainer=None, **kwargs):
            captured["trainer"] = trainer
            captured["kwargs"] = kwargs
            run_dir = project_dir / "fake_run"
            (run_dir / "weights").mkdir(parents=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"best")
            self.trainer = SimpleNamespace(save_dir=run_dir, epoch=8)
            return SimpleNamespace()

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    sentinel_trainer = object()
    monkeypatch.setattr(
        trainer_module,
        "_build_train_only_classification_trainer",
        lambda: sentinel_trainer,
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = replace(
        pipeline.build_job("overview_fire", data_path=data_path),
        project_dir=project_dir,
        output_model=output_model,
    )

    result = pipeline.train(job)

    assert captured["trainer"] is sentinel_trainer
    assert captured["kwargs"]["project"] == str(project_dir.resolve())
    assert captured["kwargs"]["val"] is True
    assert captured["kwargs"]["plots"] is False
    assert output_model.read_bytes() == b"best"
    assert result.validation_mode == "train_only"
    assert result.selection_metric == "train_loss"
    assert result.completed_epochs == 9


def test_train_only_fixed_epoch_training_selects_last_checkpoint(tmp_path, monkeypatch):
    import bda_pipeline.training.yolo_trainer as trainer_module

    data_path = tmp_path / "data"
    project_dir = tmp_path / "runs"
    output_model = tmp_path / "deployed" / "best.pt"
    _write_train_only_classification_dataset(data_path, ("fire1", "fire2", "nonfire"))
    captured: dict[str, object] = {}

    class FakeYOLO:
        def __init__(self, pretrained):
            pass

        def train(self, trainer=None, **kwargs):
            captured.update(kwargs)
            run_dir = project_dir / "fixed_run"
            (run_dir / "weights").mkdir(parents=True)
            (run_dir / "weights" / "best.pt").write_bytes(b"final")
            self.trainer = SimpleNamespace(save_dir=run_dir, epoch=19)
            return SimpleNamespace()

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    monkeypatch.setattr(
        trainer_module,
        "_build_train_only_classification_trainer",
        lambda: object(),
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = replace(
        pipeline.build_job(
            "overview_fire",
            data_path=data_path,
            epochs=20,
            patience=0,
        ),
        project_dir=project_dir,
        output_model=output_model,
    )

    result = pipeline.train(job)

    assert job.patience == 0
    assert captured["epochs"] == 20
    assert captured["patience"] == 0
    assert captured["val"] is False
    assert result.selection_metric == "last_epoch"
    assert result.completed_epochs == 20
    assert output_model.read_bytes() == b"final"


def test_facility_condition_rejects_missing_or_misnamed_class_folder(tmp_path):
    _write_classification_dataset(tmp_path, ("normal",))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("facility_condition", data_path=tmp_path)

    with pytest.raises(ValueError, match="class order does not match"):
        pipeline.validate_job(job)


def test_facility_building_requires_single_building_detection_class(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "train: images/train\nval: images/val\nnames: [building]\n",
        encoding="utf-8",
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("facility_building", data_path=data_yaml)

    pipeline.validate_job(job)

    assert job.task_type == "detect"
    assert job.output_model == Path("models/facility_building/best.pt")


def test_training_resolves_project_dir_before_calling_ultralytics(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    _write_classification_dataset(dataset, ("damage", "normal"))
    output_model = tmp_path / "deployed" / "best.pt"
    captured: dict[str, object] = {}

    class FakeYOLO:
        def __init__(self, pretrained):
            captured["pretrained"] = pretrained

        def train(self, trainer=None, **kwargs):
            captured.update(kwargs)
            run_dir = Path(kwargs["project"]) / str(kwargs["name"])
            weights = run_dir / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"trained")
            self.trainer = SimpleNamespace(save_dir=run_dir, epoch=0)
            return SimpleNamespace(save_dir=run_dir)

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))
    pipeline = YoloTrainingPipeline(
        Path(__file__).resolve().parents[1] / "configs" / "training.yaml"
    )
    monkeypatch.chdir(tmp_path)
    job = pipeline.build_job(
        "facility_condition",
        data_path=dataset,
        output_model=output_model,
        epochs=1,
    )
    job = replace(
        job,
        project_dir=Path("runs/training"),
        run_name="absolute_project_test",
        exist_ok=False,
    )

    result = pipeline.train(job)

    expected_project = (tmp_path / "runs" / "training").resolve()
    assert Path(str(captured["project"])) == expected_project
    assert result.run_dir == expected_project / "absolute_project_test"
    assert output_model.read_bytes() == b"trained"
