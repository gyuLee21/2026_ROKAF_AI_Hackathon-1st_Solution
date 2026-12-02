# Operations

## Installation

The venue laptop could not use virtual environments, so packages are installed into the system Python:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_competition_windows.ps1 -TorchCuda cu130   # or cu126 for older drivers
python scripts/check_environment.py --require-cuda
```

The script installs CUDA PyTorch first, then `requirements.txt` and `synthetic_yolo_generator/requirements.txt`, and finally
checks CUDA tensors, NumPy/OpenCV native operations and Pillow I/O.

For local development a conda environment is available:

```powershell
conda env create -f environment.yml
conda activate airbase-bda
python scripts/check_environment.py
```

The Gemini API key is never committed; put `GEMINI_API_KEY=...` in a local `.env` (see `.env.example`).

## Configuration

| File | Contents |
|---|---|
| `configs/venue.yaml` | Local override (copy of `venue.example.yaml`): mission code, server URL, inbox folder or ADB, model paths |
| `configs/mission.yaml` | Execution settings, routing, timeouts/retries, SAHI, Gemini prompt |
| `configs/field_map.yaml` | ArUco IDs and coordinates, field size, RW/TW/FA polygons |
| `configs/class_map.yaml` | Class names, facility status priority, crater sizes |
| `configs/model_paths.yaml` | Model paths, input sizes, FP16/device, per-class thresholds |
| `configs/training.yaml` | Training datasets and hyperparameters |
| `configs/schemas/`, `configs/samples/` | Competition JSON schemas and one valid sample of each file |

Execution is driven by the `execution` block (`mode`, `source`, `watch`, `send`, `poll_sec`, ...).
CLI options override it for a single run: CLI > YAML > built-in defaults. Nothing is sent to the server without `send: true` or `--send`.

## Live mission

```powershell
powershell -ExecutionPolicy Bypass -File scripts/preflight_competition.ps1   # checks, including server TCP reachability
scripts\run_live_mission.bat [MISSION_CODE]
```

Set `BDA_PYTHON` to use a specific interpreter. The launcher has two confirmations:

1. `[WAIT 1/2]` — Enter builds, validates and sends only `start.json`. A failed send or an `ignored` response is logged but
   does not block the local mission. No models are loaded yet.
2. `[WAIT 2/2]` — Enter runs the strict preflight (five weights, CUDA, class order, eight schemas, Gemini key), loads the
   reference map, warms up the models and starts watching the inbox.

New photos then enter the FIFO queue in the order their size and modification time become stable. `Ctrl+C` stops the
mission and flushes pending JSON and Gemini results for a bounded time. `Q` at either prompt aborts before the next step.

Recommended shooting order within the 180 s flight:

1. A high-altitude overview with all four ArUco markers (initializes facility status).
2. Overlapping low-altitude shots of runways and taxiways. Re-shooting a zone never erases an earlier detection.
3. For a suspicious building: a vertical position shot directly above it, then an oblique close-up of the damage.
   If the result is unclear, repeat the pair.

## Logs and outputs

The console shows one line per event: `[SEND]`, `[MODEL]`, `[WATCH]`, `[QUEUE]`, `[IMAGE]`, `[ROUTE]`, `[STOP]`.

```text
runs/<timestamp>/logs/pipeline.log      detailed stages, ArUco/SIFT results, model outputs, HTTP responses
runs/<timestamp>/image_timings.json     per-image stage timings
runs/<timestamp>/timings.json           overall timings
runs/<timestamp>/json/                  every JSON produced in this run
data/ai_outbox/                         latest JSON
data/sent/, data/failed/                send results
```

## Other entry points

```powershell
python -m bda_pipeline.app.dry_run --mission-code TEST1234                                  # dummy end-to-end run
python -m bda_pipeline.app.run_mission --mission-code TEST1234 --source local --dry-run      # real models, no sending
python -m bda_pipeline.app.run_mission --mission-code TEST1234 --source adb --dry-run       # pull photos over ADB
python -m bda_pipeline.app.calibrate_homography --image data/local_inbox/base.jpg
python -m bda_pipeline.app.benchmark_model --task low_alt_hazards --images <folder>
python -m bda_pipeline.app.send_manual_report [--send]                                      # build/send the eight JSON by hand
```

`field_workbench` offers step-by-step checks of datasets, models, ArUco/BEV, registration and routing without running a
mission; see [field_workbench/README.md](../field_workbench/README.md).

## Troubleshooting

| Symptom | Behavior / what to check |
|---|---|
| Model missing or fails to load | The live pipeline exits with an error. Check `configs/model_paths.yaml` and the weights |
| Gemini key or SDK missing | Preflight fails before the mission. API errors during a mission keep the validated template report |
| Corrupt image | That file fails; it is never replaced by a synthetic image |
| Overview or low-altitude registration fails | The photo is skipped; no position is invented |
| Server unreachable | Image processing continues; JSON stays queued and in `data/failed/`. Check `pipeline.log` |
| ADB not found | Make sure `adb` is on PATH, or use the local inbox source |
