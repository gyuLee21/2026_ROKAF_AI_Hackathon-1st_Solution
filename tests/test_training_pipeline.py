from pathlib import Path

import pytest

from bda_pipeline.training.yolo_trainer import YoloTrainingPipeline


def test_training_pipeline_builds_task_jobs_without_dataset_check():
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_damage")

    assert job.task == "overview_damage"
    assert job.data_path == Path("data/datasets/overview_damage/data.yaml")
    assert job.output_model == Path("models/overview_damage/best.pt")

    result = pipeline.train(job, dry_run=True, require_dataset=False)
    assert result.trained is False
    assert result.output_model == Path("models/overview_damage/best.pt")


def test_training_rejects_dataset_class_order_mismatch(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "names: [fire, crater_small, crater_medium, crater_big]\n",
        encoding="utf-8",
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_damage", data_path=data_yaml)

    with pytest.raises(ValueError, match="dataset class order does not match"):
        pipeline.validate_job(job)


def test_training_accepts_dataset_class_order_matching_runtime(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "names: [crater_small, crater_medium, crater_big, fire]\n",
        encoding="utf-8",
    )
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("overview_damage", data_path=data_yaml)

    pipeline.validate_job(job)
