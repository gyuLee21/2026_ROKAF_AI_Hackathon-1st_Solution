# Field Workbench

Standalone tools for checking real photos, datasets and models step by step before running a full event mission.
Results go to `runs/field_workbench/<timestamp>/`. Nothing is sent to the server, and MissionState, Gemini and the inbox
watcher are never started.

## Setup

A clean clone has no local venue config. Copy the example and edit only the venue values, or pass
`--config configs/mission.yaml` to each command.

```powershell
Copy-Item configs/venue.example.yaml configs/venue.yaml
```

## Recommended order

```text
1. tile-low-alt-hazards       split the low-altitude dataset into SAHI-sized tiles
2. prepare-facility-crops     create crops for facility classification
3. overview-fire-prepare / overview-fire-finalize / overview-fire-compare
4. overview-damage-prepare / overview-damage-finalize
5. train                      train each model (or --dry-run)
6. model-val                  quantitative evaluation of the base YOLO model
7. model-check                inference exactly as in the mission (full frame / SAHI / crops)
8. overview-check             ArUco detection and high-altitude BEV
9. registration-check         low-altitude SIFT registration
10. low-alt-hazards-map-check world coordinates and zones of detections
11. routing-check             routes for a sequence of shots
12. runtime preflight, then the event mission
```

## 1. Tiling the low-altitude dataset

The source is never modified and the output must be a new path.

```powershell
python -m field_workbench tile-low-alt-hazards `
  --config configs/venue.yaml `
  --data data/datasets/low_alt_hazards/data.yaml `
  --out data/datasets/low_alt_hazards_tiled
```

Tile size and overlap default to `event_pipeline.sahi_low_alt_hazards`. The exact class order of the 3 UXO and 3 crater
classes is checked, and boxes cut by a tile border are kept only if at least 50% is visible. Empty tiles are saved with `--keep-empty`.

## 2. Facility classification crops

```powershell
python -m bda_pipeline.app.prepare_facility_crops `
  --source data/datasets/facility_building `
  --mode unlabeled `
  --out data/labeling/dataset3_damage_only `
  --config configs/venue.yaml
```

Like the mission pipeline, only the box containing (or nearest to) the image center is used. Crops from the
train/valid/test sources all go to `dataset3_damage_only/raw`.

## 3. Training

```powershell
python -m field_workbench train --task overview_fire --data data/datasets/overview_fire
python -m field_workbench train --task overview_damage --data data/datasets/overview_damage
python -m field_workbench train --task low_alt_hazards --data data/datasets/low_alt_hazards_tiled/data.yaml
python -m field_workbench train --task facility_building --data data/datasets/facility_building/data.yaml
python -m field_workbench train --task facility_condition --data data/datasets/facility_condition
```

`overview_fire_binary` is a comparison experiment and is never deployed automatically.
To evaluate on a held-out test split:

```powershell
python -m field_workbench model-val --task facility_condition --data data/datasets/facility_condition `
  --split test --out runs/facility_condition_test
```

Add `--dry-run` to check paths and the class contract without training. Deployed weights are saved as `models/<task>/best.pt`.

## 4. Model evaluation and direct inference

```powershell
python -m field_workbench model-val --config configs/venue.yaml --task overview_fire --data data/datasets/overview_fire
python -m field_workbench model-val --config configs/venue.yaml --task low_alt_hazards --data data/datasets/low_alt_hazards_tiled/data.yaml

python -m field_workbench model-check --config configs/venue.yaml --task overview_fire --images data/venue_validation/overview
python -m field_workbench model-check --config configs/venue.yaml --task low_alt_hazards --images data/venue_validation/low_alt_hazards
```

Inference strategies:

```text
overview_fire + overview_damage: shared_bev_facility_roi_batch_classification
overview_fire:                   bev_facility_roi_batch_classification
low_alt_hazards:                 sahi
facility_building:               full_frame_building_detection
facility_condition:              classification_crop
facility_closeup:                building_detect_center_nearest_crop_classify
```

`facility_building model-val` uses the same single-image minimal-rectangle padding as the runtime `predict`. Other `model-val`
runs report base YOLO metrics, while `model-check` visually verifies the mission's six-crop classification, SAHI or full-frame
path. `overview-fire-infer` builds the BEV and six crops once and records per-zone fire and damage probabilities and the combined state.

## 5. ArUco/BEV and low-altitude registration

```powershell
python -m field_workbench overview-check `
  --config configs/venue.yaml `
  --image data/venue_validation/overview/overview_01.jpg

python -m field_workbench registration-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_hazards/low_01.jpg
```

Check ArUco IDs, corners and the BEV first, then SIFT inliers, reprojection error, the low-altitude footprint and the center zone.

As in the runtime, `overview-check` maps the outward corners of the four markers to the map's top-left, top-right, bottom-right
and bottom-left boundaries, so the BEV should include the outer edges of the markers, not just their centers. Reusing an `--out`
path first clears the previous outputs. It also produces the `FA-01`…`FA-06` crops with the same cropper as the pipeline's
`OverviewFireClassifier` (`06_facility_rois.jpg`, `07_facility_crops.jpg`, `facility_crops/FA-*.jpg`).

## 6. Low-altitude UXO/crater coordinates

```powershell
python -m field_workbench low-alt-hazards-map-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_hazards/low_01.jpg
```

Checks that one SAHI pass maps to world coordinates and RW/TW zones with the same homography. Detections outside RW/TW are
recorded with `accepted: false`.

## 7. Routing order

```powershell
Copy-Item field_workbench/examples/routing_manifest.yaml field_workbench/routing_manifest.local.yaml
python -m field_workbench routing-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --manifest field_workbench/routing_manifest.local.yaml
```

Expected routes: `overview`, `facility_position`, `facility_closeup`, `low_alt_hazards`, `ignored_geo_failure`, `ignored_outside`.
