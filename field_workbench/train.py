"""모델별 독립 학습 명령.

입력 경로:
- ``--training-config configs/training.yaml``
- ``--data``: task별 YOLO ``data.yaml``. 생략하면 training config 값을 사용한다.
- pretrained weight는 ``--pretrained`` 또는 training config에 지정한다.

출력 경로:
- 실제 학습 run은 training config의 ``runs/training`` 아래에 저장한다.
- 복사된 best weight는 task의 ``output_model`` 경로에 저장한다.
- 실행 job과 최종 경로는 ``--out`` 또는 ``runs/field_workbench/.../train/result.json``에 저장한다.

확인 목적:
- overview_fire, low_alt_hazards, facility_building, facility_condition을 서로 독립적으로 학습하고 class 순서와
  train/val dataset 계약이 맞는지 학습 전에 확인한다.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from bda_pipeline.core.time_utils import timestamp_for_path
from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.training.yolo_trainer import SUPPORTED_TASKS, YoloTrainingPipeline
from field_workbench.common import json_safe


def register(subparsers) -> None:
    parser = subparsers.add_parser("train", help="train one model and save an explicit job/result JSON")
    parser.add_argument("--task", required=True, choices=SUPPORTED_TASKS)
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-model", type=Path)
    parser.add_argument("--pretrained")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--run-name", help="Unique Ultralytics run folder name; timestamped by default")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    out_dir = args.out or Path("runs/field_workbench") / timestamp_for_path() / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = YoloTrainingPipeline(args.training_config)
    job = pipeline.build_job(
        args.task,
        data_path=args.data,
        output_model=args.output_model,
        pretrained=args.pretrained,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
    )
    job = replace(
        job,
        run_name=args.run_name or f"{args.task}_train_{timestamp_for_path()}",
        exist_ok=False,
    )
    result = pipeline.train(job, dry_run=args.dry_run, require_dataset=True)
    run_dir = result.run_dir or job.project_dir / job.run_name
    training_artifacts = (
        [str(path) for path in sorted(run_dir.rglob("*")) if path.is_file()]
        if result.trained and run_dir.is_dir()
        else []
    )
    payload = {
        "tool": "field_workbench.train",
        "task": args.task,
        "dry_run": bool(args.dry_run),
        "training_strategy": (
            "ultralytics_yolo_classification_folder_training"
            if job.task_type == "classify"
            else "ultralytics_yolo_detection_training"
        ),
        "job": json_safe(job),
        "result": json_safe(result),
        "training_artifacts": training_artifacts,
        "where_to_check": {
            "training_run": str(run_dir),
            "best_weight": str(result.best_model or job.project_dir / job.run_name / "weights/best.pt"),
            "deployed_weight": str(job.output_model),
        },
    }
    report_path = atomic_write_json(out_dir / "result.json", payload)
    logging.getLogger("field_workbench.train").info("training result=%s", report_path)
    print(f"result: {report_path}")
    return 0
