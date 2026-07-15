# Overview Fire Classification Workflow

## 1. Prepare top-view crops

Run from the repository root:

```powershell
python -m field_workbench overview-fire-prepare `
  --source "C:\Users\Admin\Pictures\화재 판정용" `
  --workspace "data\labeling\overview_fire_20260714" `
  --reference "DJI_20260714155146_0073_D.JPG"
```

The command copies the source images and creates the exact FA-01 through FA-06
crops used by the runtime classifier. The reference image requires all four
configured ArUco markers. A later image uses four-marker ArUco homography when
available, or SIFT registration against the reference BEV when at least two
expected markers are visible. Images with fewer markers are rejected instead
of being mistaken for top views.

To avoid slowing ordinary low-altitude images, contrast/CLAHE ArUco retries run
only when the first detector pass already sees at least two expected markers.

Review `previews/*__alignment.jpg` and `previews/*__facility_crops.jpg` before
labeling.

## 2. Label in X-AnyLabeling

Run `data\labeling\overview_fire_20260714\label_with_xanylabeling.bat`.

1. Press `Ctrl+3` and choose `MultiClass`.
2. Select exactly one flag for every crop: `fire1`, `fire2`, or `nonfire`.
3. Use `D` for next, `A` for previous, and `Ctrl+D` for next unlabeled.
4. Confirm that every PNG has a sibling JSON annotation before closing.

## 3. Finalize the grouped split

```powershell
python -m field_workbench overview-fire-finalize `
  --workspace "data\labeling\overview_fire_20260714" `
  --out "data\datasets\overview_fire" `
  --val-fraction 0.20 `
  --seed 42
```

All six crops from one source image stay in the same split. The finalizer also
rejects missing or ambiguous flags, empty classes, and exact train/val image
leakage.

## 4. Train and validate

```powershell
python -m field_workbench train `
  --task overview_fire `
  --data "data\datasets\overview_fire"

python -m field_workbench model-val `
  --task overview_fire `
  --data "data\datasets\overview_fire"
```

The training command uses the existing overview-fire configuration and writes
the selected model to `models\overview_fire\best.pt`. Runtime inference maps
both `fire1` and `fire2` to the official JSON status `fire`; `nonfire` maps to
`normal`.

When no independent validation images are available, finalize with
`--val-fraction 0`. The classification trainer then uses all labeled crops for
training, applies early stopping to training loss, and stores the lowest-loss
checkpoint as `best.pt`. Metrics from this mode are not validation accuracy;
run `model-val` only after adding a separately captured validation split.

Pass `--patience 0` for fixed-epoch train-only runs. In that mode there is no
early stopping or per-epoch train-loss model selection; the final epoch is
stored as `best.pt` for deployment.

## Timed end-to-end inference

Run homography, six facility crops, classification, final fire mapping, and
per-stage timing in one command:

```powershell
python -m field_workbench overview-fire-infer `
  --input "C:\Users\Admin\Pictures\화재 판정용" `
  --latest 5 `
  --reference "C:\path\to\a\four-marker-reference.JPG" `
  --out runs\field_workbench\overview_fire_new5
```

The output directory contains BEV images, six crops per input, annotated
results, per-image JSON files, `inference_report.json`, and
`timing_report.txt`. Four-marker images use ArUco homography. Later images with
at least two expected markers use SIFT registration against the supplied
reference. The initial reference can never use SIFT recovery.

## Runtime parity contract

The repository permanently uses
`data/reference/overview/DJI_20260714155146_0073_D.JPG` as the geometry-only
reference configured by `event_pipeline.overview.reference_image`. Mission
startup validates its four ArUco markers, creates the 5000x4000 BEV, and builds
the SIFT cache before current images arrive. No fire classification from this
historical image is loaded; facility state starts with the first current
overview observation.

The preparation, standalone inference, and mission runtime share these rules:

| Stage | Shared implementation or configuration |
|---|---|
| Raw preprocessing | `ImagePreprocessor` with `event_pipeline.preprocessing` |
| Initial BEV | `OverviewMapBuilder`, four markers, outward marker corners |
| Later 2-3-marker BEV | `overview_recovery.py` and `overview.sift_recovery_registration` |
| Facility crops | `FacilityRoiCropper`, six configured ROI overrides |
| Model input | square padding with value 114, then classification at 512 px |
| Classes | `fire1`, `fire2`, `nonfire` in `configs/class_map.yaml` order |
| Acceptance | per-class thresholds from `configs/model_paths.yaml` |
| Final status | `fire1`/`fire2` to `fire`; `nonfire` to `normal` |

`field_workbench train --task overview_fire` calls the same
`YoloTrainingPipeline` used by the `bda_pipeline` training entry point. Do not
resize, normalize, or crop the labeling images separately after preparation.
