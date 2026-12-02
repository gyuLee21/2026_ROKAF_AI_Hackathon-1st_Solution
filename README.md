<div align="center">

# Airbase BDA — Drone Reconnaissance and Battle Damage Assessment

**🏆 1st Place (Air Force Chief of Staff Award) — AI Competition, 8th R.O.K. Air Force Hackathon (2026)**

Team: Gyuyeon Lee · Jihwan Shin · Junhwa Shin

</div>

An end-to-end pipeline that turns drone photos of a scale-model airbase into battle damage assessment (BDA) reports.
During a 3-minute mission the drone pilot only flies; every photo that lands on the laptop is routed, analyzed and
merged into a mission state, and the results are sent automatically to the competition dashboard as eight JSON reports.

## What it does

| Task | How |
|---|---|
| **Map registration** | ArUco markers on the field give a homography to a 5000 × 4000 px bird's-eye-view (BEV) map at 1 cm = 10 px. Photos without enough markers are registered to the cached BEV with SIFT + FLANN + USAC_MAGSAC |
| **Facility fire / damage** | From a high-altitude overview, six fixed facility ROIs (FA-01…FA-06) are cropped from the BEV and classified by two YOLO classifiers (`fire1/fire2/nonfire`, `damage/normal`) |
| **Close-up exterior damage** | A two-shot protocol: a top-down "position" shot localizes the facility, the next oblique shot is checked by a building detector + damage classifier |
| **UXO and craters** | Low-altitude runway/taxiway photos run one 6-class YOLO detector (3 UXO types, 3 crater sizes) with SAHI tiling; detections are mapped to world coordinates and zones |
| **Runway availability** | Crater positions on the runway give the longest usable segment and the runway operating status |
| **Situation report** | Gemini writes a 50–100 character report from rule-computed values; the output is validated and falls back to a template if it deviates |
| **Delivery** | Only JSON that changed since the last successful send is posted, on a background worker with retry, so image processing never waits on the network |

## Pipeline

```mermaid
flowchart LR
    IN["Drone photo<br/>(inbox watcher, FIFO)"] --> R{ImageRouter}
    R -->|"4 ArUco markers"| OV["Overview<br/>ArUco homography → BEV"]
    R -->|"2–3 markers"| OVS["Overview<br/>SIFT recovery → BEV"]
    R -->|"0–1 markers,<br/>facility target pending"| FC["Facility close-up<br/>building det. + damage cls."]
    R -->|"0–1 markers"| GEO["Geolocate<br/>SIFT + MAGSAC"]
    GEO -->|"center in FA zone"| POS["Position shot<br/>(reserve target)"]
    GEO -->|"center in RW/TW"| LOW["Low altitude<br/>UXO + crater SAHI"]
    OV & OVS --> CLS["6 ROI crops<br/>fire + damage cls."]
    CLS & FC & LOW --> MS[("MissionState")]
    POS --> MS
    MS --> JS["8 JSON reports<br/>schema check"] --> TX["Changed-only sender<br/>→ dashboard"]
    MS --> GM["Gemini report<br/>(async, validated)"] --> JS
```

Design rules that kept the system reliable under competition conditions:

- **Separation of concerns** — the router only picks a flow; detectors never send JSON; geometry code never calls YOLO.
  Thresholds, marker coordinates and zone polygons live in YAML so venue changes do not touch code.
- **Positive-only state** — a later photo that misses an object never deletes an earlier detection.
  Facility status merges as `fire > destroy > normal`, and each zone keeps at most one UXO/crater (competition rule).
- **No silent degradation** — in the live configuration a missing model or class-map mismatch fails preflight instead
  of falling back to dummy results; registration failures are logged and skipped, never guessed.
- **Resident models** — all five models are loaded and warmed up once before take-off.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design.

## Models

| Model | Task | Input | Result (validation/test) |
|---|---|---|---|
| `overview_fire` | Classification: fire1 / fire2 / nonfire | 512 px ROI crop | top-1 96.7%, fire recall 100% |
| `overview_damage` | Classification: damage / normal | 512 px ROI crop | — |
| `low_alt_hazards` | Detection: cluster / dumb / missile UXO, small / medium / big crater | 1024 px SAHI tiles | mAP50-95 0.921 |
| `facility_building` | Detection: building | 640 px full frame | mAP50 0.972, mAP50-95 0.843 |
| `facility_condition` | Classification: damage / normal | 512 px padded crop | test top-1 100% (44 images) |

Weights are in `models/` (the 175 MB detector via Git LFS) with checksums in [models/model_manifest.json](models/model_manifest.json).
Image datasets are not included. Training procedures are described in [docs/MODELS.md](docs/MODELS.md).

## Quick start

```powershell
python -m pip install -r requirements.txt
python scripts/check_environment.py

# End-to-end run with dummy detections, no models or server needed
python -m bda_pipeline.app.dry_run --mission-code TEST1234

# Process photos placed in data/local_inbox without sending anything
python -m bda_pipeline.app.run_mission --mission-code TEST1234 --source local --dry-run

# Tests
python -m pytest tests -q
```

Venue-specific values (mission code, server URL, inbox folder) go in `configs/venue.yaml`,
created from [configs/venue.example.yaml](configs/venue.example.yaml). Venue photos and image datasets are not published;
the event pipeline needs one four-marker overview photo as its reference map (see
[data/reference/overview](data/reference/overview/README.md)). The live two-step launcher and
operating procedure are in [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Repository layout

```text
bda_pipeline/             Runtime package
  app/                    CLI entry points (live mission, run, dry run, training, validation tools)
  pipeline/               ImageRouter, event pipeline, changed-only sender
  vision/                 ArUco, homography, BEV, SIFT/MAGSAC registration, zone mapping
  detectors/              Overview classifiers, SAHI hazard detector, facility detector/classifier
  analysis/               Runway availability and result analysis
  core/                   Config loading, MissionState, preflight checks, logging
  reporting/              JSON builders, schema validation, Gemini report client
  io/                     Inbox watcher, ADB receiver, HTTP client, run archive
  training/ calibration/ diagnostics/
field_workbench/          Step-by-step field tools: dataset prep, labeling, model checks, registration checks
synthetic_yolo_generator/ Copy-paste synthetic data generator (auxiliary augmentation)
configs/                  Mission, field map, class map, model paths, training, JSON schemas and samples
models/                   Deployed weights and manifest
data/                     Reference map image, small datasets, runtime folders (inbox, outbox, sent, failed)
scripts/                  Windows launchers, environment check, training scripts
tests/                    Unit and integration tests
docs/                     Architecture, operations, models, competition notes
```

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Routing, registration, each analysis flow, mission state, JSON delivery |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Installation, live mission launcher, logs, manual report sending, troubleshooting |
| [docs/MODELS.md](docs/MODELS.md) | Datasets, training and validation of the five models |
| [docs/COMPETITION.md](docs/COMPETITION.md) | Task summary and the JSON/dashboard contract |
| [field_workbench/README.md](field_workbench/README.md) | Field tools |
| [synthetic_yolo_generator/README.md](synthetic_yolo_generator/README.md) | Synthetic data generator |

## History

This repository is a cleaned copy of the team's private competition repository, with competition briefing material
and venue photos removed from the entire history. `main` is the version run at the competition plus documentation cleanup. Each team member's development branch is preserved as an
`archive/*` tag (for example `archive/jihwan2`, the final branch, and `archive/main-original`).
