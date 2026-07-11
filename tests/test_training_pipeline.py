from pathlib import Path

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
