# Architecture

## Goal and module boundaries

The program is started once during the preparation minute and must then run without anyone touching the laptop:

```text
photo received → stable-file check → FIFO queue → ImageRouter picks one flow
→ results merged into MissionState → mapped to the competition JSON
→ only JSON that changed since the last successful send is posted
→ inputs, registrations, detections, JSON and logs archived per run
```

| Module | Responsibility |
|---|---|
| `io/` | Inbox watcher, image queue, ADB receiver, HTTP sending, run archive |
| `pipeline/image_router.py` | Chooses the first-level flow for an image, nothing else |
| `pipeline/event_pipeline.py` | Orders the flows and state transitions |
| `vision/` | ArUco, homography, BEV, SIFT/MAGSAC, coordinate transforms, polygon tests |
| `detectors/` | Overview fire/damage classification, low-altitude hazards, building detection, facility condition and crop policy |
| `core/mission_state.py` | Confirmed mission results and the pending facility target |
| `reporting/` | Converts state into the eight competition JSON files and validates schemas |
| `pipeline/changed_sender.py` | Payload hashing, changed-only sending, retry |

The router does not know model internals, detectors do not send JSON, and geometry code never calls YOLO.
Because of these boundaries, a different model, threshold, shooting order or server address on the day only changes one module or config file.

## Startup

`scripts/run_live_mission.bat` starts in two operator-confirmed steps. The first only builds, validates and sends `start.json`.
The second runs a strict preflight, loads the permanent reference map, warms up the five models and starts watching the inbox.

The permanent reference image `data/reference/overview/DJI_20260714155146_0073_D.JPG` (all four ArUco markers visible) is turned
into the 5000 × 4000 BEV and a global SIFT descriptor/FLANN index once at startup. It supplies geometry only; its historical
fire state is never applied. The first *current* overview initializes facility status, so pilots are asked to shoot an overview first.

## Routing

A photo enters the queue once its size and modification time are stable. `EventMissionPipeline.process_image()` passes it to the router:

```text
4 expected ArUco markers               → OVERVIEW (direct ArUco homography)
2–3 expected markers                   → OVERVIEW (SIFT recovery against the reference BEV)
0–1 markers + pending facility target  → FACILITY_CLOSEUP
0–1 markers, no target                 → GEOLOCATE

GEOLOCATE (SIFT + USAC_MAGSAC):
  registered, image center inside an FA polygon     → FACILITY_POSITION_CONFIRMATION
  registered, image center inside an RW/TW polygon  → LOW_ALT_UXO
  registration failed or outside all polygons       → logged and skipped, no detector runs
```

A registration failure is never interpreted as a facility close-up: a real UXO photo can also fail because of blur,
lighting or too little overlap.

## Overview flow (facility fire and damage)

```text
overview photo → homography (ArUco, or SIFT/MAGSAC for 2–3 markers)
→ warpPerspective into the 5000 × 4000 BEV (500 × 400 cm field, 10 px/cm)
→ six 80 × 80 cm crops for FA-01…FA-06, created once with their zone attached
→ overview_fire (fire1 / fire2 / nonfire) and overview_damage (damage / normal) on the same crop batch
→ merged with the existing state as fire > destroy > normal
```

- Crops carry their zone from creation, so zones are never re-estimated from box positions.
- `fire1`/`fire2` → `fire`; `nonfire` → `normal`. Below the class threshold (0.60 for fire) a result is *uncertain*:
  the first overview is rejected as a whole, later overviews simply do not update that zone. Damage needs 0.70.
- No SAHI or tiling: each ROI is a single classifier input.

## Low-altitude flow (UXO and craters)

Low-altitude photos are **not** warped before YOLO, because interpolation would blur small UXO and crater edges.
The homography is used only for localization:

```text
original photo → SIFT features → match once against the cached BEV index (FLANN + Lowe ratio test)
→ USAC_MAGSAC homography and inliers → H_low_to_bev → H_low_to_world
→ if the image center is in RW/TW: one SAHI pass of low_alt_hazards (1024 px tiles, overlap 0.20, batch 4)
→ UXO box centers and crater centers/corners transformed to world coordinates
→ only detections inside RW/TW polygons are accepted → merged into MissionState
```

The three steps are complementary: SIFT finds keypoints and descriptors, FLANN with the ratio test proposes unambiguous
matches, and MAGSAC keeps only matches consistent with one plane homography. The map's features are computed once,
so each photo costs one SIFT extraction, one FLANN query and one MAGSAC.

The detector classes are `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big`; the class decides the
crater size, and the world-space box area is kept only as a diagnostic. If SAHI runs out of GPU memory at batch 4 it retries
with 2 and 1; if that still fails the image fails rather than silently falling back to a less accurate full-frame pass.

LoFTR was evaluated as a fallback matcher but not added: its features depend on both images, so the map cannot be pre-indexed,
and venue photos did not show a SIFT failure rate that justified the extra latency.

## Facility close-up flow (two shots)

One photo cannot both localize a building and judge its exterior, so two consecutive shots are used.

1. **Position shot** — taken almost straight down above the building. SIFT/MAGSAC registration checks that the image center
   lies in an FA polygon, and a `FacilityCloseupTarget` (zone, world position, map version) is stored. No damage model runs.
2. **Damage shot** — the next non-overview photo, taken obliquely with the building centered. Because a target is pending it is
   routed to `FACILITY_CLOSEUP` without registration:
   - `facility_building` detects buildings on the full frame; the box containing the image center (else the nearest one) is selected
   - the box is clipped (not expanded) and padded to a square with gray (114) to preserve the aspect ratio; with no detection the
     central 60% of the frame is used
   - `facility_condition` classifies the crop; below 0.70 confidence the result is uncertain and nothing changes
   - `damage` promotes the zone to `destroy`, but an existing `fire` is kept (`fire > destroy`)
   - the target is consumed once

An overview arriving between the two shots is processed first and the target is kept.

## Models at runtime

All five models are independent, loaded once after the second confirmation and kept resident (FP16):

```text
overview_fire       models/overview_fire/best.pt        (n-cls, 512)
overview_damage     models/overview_damage/best.pt      (n-cls, 512)
low_alt_hazards     models/low_alt_hazards/best.pt      (m, 1024 tiles)
facility_building   models/facility_building/best.pt    (n, 640)
facility_condition  models/facility_condition/best.pt   (n-cls, 512)
```

In the live configuration a missing weight or a class-order mismatch with `configs/class_map.yaml` fails preflight;
dummy results exist only in the explicit dry run. Classification folders are checked against Ultralytics' alphabetical
`ImageFolder` order (`damage=0`, `normal=1`).

Image preprocessing and SIFT/MAGSAC run on the CPU; the global SIFT cache for the first overview overlaps with GPU inference.
Registration failures, position shots and off-map photos never trigger GPU inference.

## MissionState and merging

Detector outputs never go straight to JSON; they are merged into `MissionState` first
(map version, pending facility target, craters, facilities, UXO clusters, runway available length, report text).

- **UXO** — only inside RW/TW; at most one per zone (competition rule). Repeated observations of the same zone are merged and
  the representative is chosen by inlier count, confidence and reprojection error. A later miss never deletes an earlier detection.
- **Craters** — also positive-only; at most one per zone and five overall, best observation chosen the same way.
- **Facilities** — `fire > destroy > normal`; a later normal overview never overrides a confirmed fire or destroy.
- **Runway** — `analysis/runway_analyzer.py` computes the longest crater-free runway segment, which determines the operating status.

## JSON delivery

```text
state update → build the related payloads → schema validation → stable hash
→ compare with the last successfully sent hash
→ if different: immutable snapshot into a priority send queue, sent by a separate worker
→ if equal: skip
```

| Change | Files |
|---|---|
| Mission start | `start.json` |
| UXO added or changed | `uxo_detect.json`, `uxo_count.json` |
| Craters changed | `crater_detect.json`, `crater_count.json`, `runway_status.json` |
| Facility status changed | `facility_status.json` |
| Report-relevant values changed | `report.json` |

The image thread never waits for the network. Failed sends stay pending and in `data/failed/`, and are retried before the next
image and on shutdown. Only `start.json` is sent synchronously, as part of the start procedure.

## Situation report (Gemini)

```text
state confirmed → code computes report time, runway crater count, available length,
                  operating status and whether operations are possible
→ a template report.json that already passes validation is sent immediately
→ a snapshot of the summary goes to a Gemini worker (one active + latest pending request)
→ output must be 50–100 characters, contain the report time and match every computed value
→ one retry; otherwise the template report stays
```

Gemini only writes the sentence and never recalculates numbers. In testing it once replaced the required term 폭파구 (crater)
with 분화구, so the prompts pin the terminology and the post-check rejects any deviation. The report signature excludes the
time, so the passage of time alone does not trigger new API calls.

## Designed for venue changes

- Marker IDs and coordinates, field size and RW/TW/FA polygons: `configs/field_map.yaml`
- SIFT feature counts, MAGSAC thresholds, SAHI tiles and batch, overview ROI settings: `configs/mission.yaml`
- Model paths, input sizes, per-class thresholds: `configs/model_paths.yaml`
- Training and calibration code are never imported by the event pipeline
- Every failure is logged with route, image id, registration quality, target and state change

## Diagnostics

- `bda_pipeline.app.benchmark_model` runs a single model flow with the real config and records cold/warm latency, P50/P95/max
  and peak VRAM, to check the 180 s budget on the venue GPU.
- `bda_pipeline.app.validate_overview_fire` compares the six-crop fire classifier with a ground-truth zone manifest and reports
  per-zone TP/TN/FP/FN, recall, precision and uncertain rate. The venue gate was recall ≥ 0.99, precision ≥ 0.95 and no uncertain zones.
