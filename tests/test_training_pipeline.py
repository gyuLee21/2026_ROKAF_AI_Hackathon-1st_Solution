from pathlib import Path

from bda_pipeline.training.yolo_trainer import YoloTrainingPipeline


def test_training_pipeline_builds_task_jobs_without_dataset_check():
    pipeline = YoloTrainingPipeline("configs/training.yaml")
    job = pipeline.build_job("crater")

    assert job.task == "crater"
    assert job.data_path == Path("data/datasets/crater/data.yaml")
    assert job.output_model == Path("models/crater/best.pt")

    result = pipeline.train(job, dry_run=True, require_dataset=False)
    assert result.trained is False
    assert result.output_model == Path("models/crater/best.pt")
