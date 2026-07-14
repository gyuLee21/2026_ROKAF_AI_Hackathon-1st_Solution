import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from bda_pipeline.training.yolo_trainer import YoloTrainingPipeline


@pytest.mark.parametrize(
    ("task", "pretrained", "task_type"),
    (
        ("overview_fire", "models/pretrained/yolo26n-cls.pt", "classify"),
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
    _write_classification_dataset(tmp_path, ("fire", "non_fire"))
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_fire", data_path=tmp_path)

    pipeline.validate_job(job)

    assert job.task_type == "classify"
    assert job.pretrained == "models/pretrained/yolo26n-cls.pt"
    assert job.imgsz == 512
    assert job.output_model == Path("models/overview_fire/best.pt")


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

        def train(self, **kwargs):
            captured.update(kwargs)
            run_dir = Path(kwargs["project"]) / str(kwargs["name"])
            weights = run_dir / "weights"
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"trained")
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
