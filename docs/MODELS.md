# Models and training

Five independent Ultralytics YOLO models are deployed. Paths, sizes and SHA-256 checksums are recorded in
[models/model_manifest.json](../models/model_manifest.json); input sizes and per-class thresholds in `configs/model_paths.yaml`.

| Model | Task | Classes | Input | Base |
|---|---|---|---|---|
| `overview_fire` | Classification | `fire1`, `fire2`, `nonfire` | 512 | YOLO26n-cls |
| `overview_damage` | Classification | `damage`, `normal` | 512 | YOLO26n-cls |
| `low_alt_hazards` | Detection | `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big` | 1024 tiles | YOLO26m |
| `facility_building` | Detection | `building` | 640 | YOLO26n |
| `facility_condition` | Classification | `damage`, `normal` | 512 | YOLO26n-cls |

Before training, detection class names in `data.yaml` and classification folder names (alphabetical, as Ultralytics
`ImageFolder` assigns IDs) are checked against `configs/class_map.yaml`; a mismatch stops training.
Large images, ZIPs, caches and `runs/` are not stored in Git.

## Overview fire

Classifies each of the six BEV facility crops. `fire1` and `fire2` both map to the official status `fire`, `nonfire` to `normal`.

```powershell
# 1. Copy source top views and create the exact runtime crops (FA-01…FA-06)
python -m field_workbench overview-fire-prepare --source <top-view folder> `
  --workspace data\labeling\overview_fire_<date> --reference DJI_20260714155146_0073_D.JPG
# 2. Label each crop with exactly one flag in X-AnyLabeling (label_with_xanylabeling.bat in the workspace)
# 3. Split by source image so the six crops of one photo stay together
python -m field_workbench overview-fire-finalize --workspace data\labeling\overview_fire_<date> `
  --out data\datasets\overview_fire --val-fraction 0.20 --seed 42
# 4. Train and validate
python -m field_workbench train --task overview_fire --data data\datasets\overview_fire
python -m field_workbench model-val --task overview_fire --data data\datasets\overview_fire
```

Candidates were compared with `overview-fire-compare` and selected by top-1 accuracy, then fire recall, fire F1 and lowest
validation loss. The deployed model (epoch 30) reached 96.7% top-1 with 100% fire recall and F1 on validation.
`bda_pipeline.app.validate_overview_fire` is the venue gate (recall ≥ 0.99, precision ≥ 0.95, no uncertain zones).

## Overview damage

Independent of the close-up model, but uses the same six crops so registration and cropping run once per overview.

```powershell
python -m field_workbench overview-damage-prepare
python -m field_workbench overview-damage-finalize --overwrite   # 80:20 split by source image
python -m field_workbench train --task overview_damage
python -m field_workbench model-val --task overview_damage --data data\datasets\overview_damage
```

At runtime a damage result below 0.70 confidence does not update the zone.

## Low-altitude hazards (UXO + craters)

One 6-class detector replaces separate UXO and crater models, so each runway/taxiway photo needs a single SAHI pass.
The deployed model (epoch 84) reached mAP50-95 0.921 on validation.

```powershell
# Split the dataset into SAHI-sized tiles (same tile/overlap as runtime; boxes kept if ≥ 50% visible)
python -m field_workbench tile-low-alt-hazards --data data\datasets\low_alt_hazards\data.yaml `
  --out data\datasets\low_alt_hazards_tiled
python -m field_workbench train --task low_alt_hazards --data data\datasets\low_alt_hazards_tiled\data.yaml
```

`synthetic_yolo_generator/` can add copy-paste synthetic scenes from RGBA cut-outs, used only as auxiliary augmentation
alongside real photos.

## Facility building detector

| Item | Value |
|---|---|
| Data | 270 images, 1,053 boxes (train 197 / valid 34 / test 39 images) |
| Training | imgsz 640, batch 8, up to 100 epochs, patience 20 (early-stopped at 95) |
| Best validation | epoch 75 — precision 0.920, recall 0.945, mAP50 0.972, mAP50-95 0.843 |

At runtime the box containing the image center is preferred, otherwise the one closest to the center.

## Facility condition classifier

Crops are produced with the same selection and square-padding policy as the runtime, then labeled by hand as `damage` or `normal`.
Synthetic damage stickers are not used.

```powershell
python -m bda_pipeline.app.prepare_facility_crops --source data/datasets/facility_building --mode unlabeled `
  --out data/labeling/dataset3_damage_only --config configs/mission.yaml
python -m bda_pipeline.app.prepare_facility_condition_dataset --source data/labeling/dataset3_damage_only/labeled `
  --out data/datasets/facility_condition --seed 42 --replace
python -m field_workbench train --task facility_condition --data data/datasets/facility_condition --epochs 200 --patience 20
python -m field_workbench model-val --task facility_condition --data data/datasets/facility_condition --split test
```

| Item | Value |
|---|---|
| Data | 291 crops (damage 159, normal 132); stratified random 70/15/15 split, seed 42 |
| Training | imgsz 512, batch 16, up to 200 epochs, patience 20 (early-stopped at 24) |
| Test | top-1 100% (damage 24/24, normal 20/20) |

The split is random per image, so neighboring frames of one video can land in different splits; the 100% test score reflects
this data distribution, and field validation on newly captured footage is the real generalization check.

## Training all models

```powershell
python -m bda_pipeline.app.train_models --task <name> --dry-run --skip-data-check   # inspect
python -m bda_pipeline.app.train_models --task all
```

Per-task settings (dataset paths, epochs, batch, pretrained weights) are in `configs/training.yaml`.
