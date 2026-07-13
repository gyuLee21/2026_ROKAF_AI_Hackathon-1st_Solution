"""Train task-specific YOLO models."""

from __future__ import annotations

import argparse
from bda_pipeline.training.yolo_trainer import SUPPORTED_TASKS, TrainingJob, YoloTrainingPipeline


def _print_job(job: TrainingJob) -> None:
    print(f"[{job.task}]")
    print(f"  task_type: {job.task_type}")
    print(f"  data: {job.data_path}")
    print(f"  output_model: {job.output_model}")
    print(f"  pretrained: {job.pretrained}")
    print(f"  epochs/imgsz/batch: {job.epochs}/{job.imgsz}/{job.batch}")
    print(f"  project_dir: {job.project_dir}")
    print(f"  device: {job.device}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent training for overview, UXO, facility building, and facility condition models."
    )
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--task", choices=[*SUPPORTED_TASKS, "all"], required=True)
    parser.add_argument("--data-path", help="YOLO data.yaml or classification dataset root for one task.")
    parser.add_argument("--dataset-root", help="Root containing each configured task dataset.")
    parser.add_argument("--output-model", help="Destination best.pt path. Use only with a single task.")
    parser.add_argument("--pretrained")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print jobs without training.")
    parser.add_argument("--skip-data-check", action="store_true", help="Do not require dataset YAML during dry planning.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.task == "all" and (args.data_path or args.output_model):
        raise SystemExit("--data-path and --output-model can only be used with a single --task")

    pipeline = YoloTrainingPipeline(args.config)
    tasks = list(SUPPORTED_TASKS) if args.task == "all" else [args.task]
    require_dataset = not args.skip_data_check

    for task in tasks:
        job = pipeline.build_job(
            task=task,
            data_path=args.data_path,
            dataset_root=args.dataset_root,
            output_model=args.output_model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            pretrained=args.pretrained,
            workers=args.workers,
            patience=args.patience,
        )
        _print_job(job)
        result = pipeline.train(job, dry_run=args.dry_run, require_dataset=require_dataset)
        if result.trained:
            print(f"  trained best: {result.best_model}")
            print(f"  copied to: {result.output_model}")
        else:
            print("  dry-run: training not started")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
