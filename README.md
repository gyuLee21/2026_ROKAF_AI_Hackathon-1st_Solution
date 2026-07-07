# AI Competition Project

AI competition project workspace.

This repository is organized to keep competition documents, data, models, source code, outputs, tests, and utility scripts separated. The current code is a pre-competition scaffold, so modules are intentionally split by responsibility to make on-site changes easier.

## Folder Structure

```text
repo-name/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|
|-- docs/
|   |-- requirements.md
|   |-- rules-summary.md
|   |-- api-spec.md
|   |-- codex-implementation-prompt.md
|   |-- materials/
|   |   |-- competition-brief.pdf
|   |   `-- maicon_drone_server_object_detection_notes.md
|   `-- meeting-notes/
|
|-- data/
|   |-- samples/
|   |-- raw/
|   `-- processed/
|
|-- models/
|-- notebooks/
|
|-- src/
|   |-- main.py
|   |-- config/
|   |   `-- settings.py
|   |-- vision/
|   |   |-- crater/
|   |   |   |-- detect.py
|   |   |   `-- count.py
|   |   |-- runway/
|   |   |   `-- status.py
|   |   |-- facility/
|   |   |   `-- classify.py
|   |   `-- uxo/
|   |       |-- detect.py
|   |       `-- count.py
|   |-- report/
|   |   `-- llm_report.py
|   |-- schemas/
|   |   |-- start.schema.json
|   |   |-- crater_detect.schema.json
|   |   |-- crater_count.schema.json
|   |   |-- runway_status.schema.json
|   |   |-- facility_status.schema.json
|   |   |-- uxo_detect.schema.json
|   |   |-- uxo_count.schema.json
|   |   `-- report.schema.json
|   `-- utils/
|       |-- image_utils.py
|       |-- json_utils.py
|       `-- geometry.py
|
|-- outputs/
|   |-- start.json
|   |-- crater_detect.json
|   |-- crater_count.json
|   |-- runway_status.json
|   |-- facility_status.json
|   |-- uxo_detect.json
|   |-- uxo_count.json
|   `-- report.json
|
|-- tests/
`-- scripts/
```

## Directory Roles

- `docs/`: Competition rules, requirements, API notes, implementation prompts, meeting notes, and original reference materials.
- `docs/materials/`: Original competition-related files and external notes.
- `data/`: Input and intermediate data.
- `data/samples/`: Small sample files for quick checks and development.
- `data/raw/`: Original raw data from the competition environment.
- `data/processed/`: Preprocessed data generated from raw inputs.
- `models/`: Model weights, checkpoints, and exported inference artifacts.
- `notebooks/`: Experiments, analysis notebooks, and one-off exploration.
- `src/`: Main implementation package.
- `src/config/`: Runtime settings and environment-specific configuration.
- `src/vision/`: Computer vision modules split by task.
- `src/report/`: Report generation logic.
- `src/schemas/`: JSON schemas for expected inputs and outputs.
- `src/utils/`: Shared image, JSON, and geometry helpers.
- `outputs/`: Pipeline output JSON files.
- `tests/`: Unit tests and integration tests.
- `scripts/`: Helper scripts for local runs, setup, checks, or batch processing.
