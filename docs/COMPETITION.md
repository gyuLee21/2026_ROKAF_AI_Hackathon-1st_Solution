# Competition summary

**8th R.O.K. Air Force Hackathon — AI Competition (2026):** AI-based airbase reconnaissance and battle damage assessment (BDA).
A drone surveys a scale-model airbase, the photos are analyzed on a venue-provided laptop, and the results are sent as JSON
to the competition dashboard.

## What had to be reported

- **Craters** on the runway and taxiways: zone and size (big / medium / small), the runway crater count, and the available
  runway length (the longest consecutive crater-free runway segment)
- **Facilities**: the state of six facilities in fixed zones — `normal`, `destroy` or `fire`
- **Unexploded ordnance (UXO)** on the runway and taxiways: zone and type (`cluster` / `dumb` / `missile`), and the runway UXO count
- **Situation report**: a short report generated with an LLM from the confirmed results
- **Mission time**: from take-off to landing

The flight lasts only a few minutes and the laptop may not be touched after take-off, so the pipeline had to run unattended
from the first photo to the last JSON. All detection and inference ran locally; an LLM API was used only for the report text.

## JSON contract

Eight files, UTF-8, each containing the mission code. `start.json` is sent once before take-off; the others may be sent
repeatedly in any order, and only data received before landing counts.

| File | Contents |
|---|---|
| `start.json` | Mission start |
| `crater_detect.json`, `crater_count.json` | Crater zones and sizes, runway crater count |
| `runway_status.json` | Available length and operating status |
| `facility_status.json` | Status per facility `zone` |
| `uxo_detect.json`, `uxo_count.json` | UXO zones and types, runway UXO count |
| `report.json` | Situation report |

Schemas are in `configs/schemas/` and valid examples in `configs/samples/`. Each file is posted as `multipart/form-data`
(field `file`, content type `application/json`) to the dashboard URL configured in `configs/venue.yaml`.
Without `--send` (or `execution.send: true`) no request is made.
