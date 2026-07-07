# teamaf

AI 기반 공군 비행기지 정찰 및 전투피해평가(BDA) 대회용 Python 파이프라인입니다.

목표는 웹 UI나 별도 대시보드가 아니라, 드론 이미지 수신부터 분석 결과 JSON 생성/전송까지 한 번에 실행되는 로컬 자동화 파이프라인을 만드는 것입니다. 모델 파일과 현장 데이터가 없어도 dummy mode로 끝까지 실행됩니다.

## Pipeline

```text
mission_code 입력
-> start.json 생성/선택 전송
-> local 또는 ADB 이미지 수신
-> ArUco Homography 계산 또는 cache/fallback
-> crater/facility/uxo detector 실행
-> world coordinate를 RW/TW/FA zone으로 변환
-> crater/runway/facility/uxo 분석
-> Gemini API 보고서 생성 또는 템플릿 fallback
-> 8개 JSON 생성 및 schema validation
-> --send일 때 /dashboard_json multipart 전송
-> runs/<timestamp>/에 입력, JSON, 로그, timing 백업
```

## Install

### Conda Recommended

대회장 노트북에서는 전용 conda 환경을 권장합니다.

```bash
conda env create -f environment.yml
conda activate maicon-bda
python scripts/check_environment.py
```

이미 환경을 만들어둔 상태에서 패키지만 다시 맞추려면:

```bash
conda activate maicon-bda
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

### venv Alternative

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_environment.py
```

## Environment

`.env.example`을 참고해 로컬에 `.env`를 만듭니다. 실제 키는 git에 올리지 않습니다.

```text
GEMINI_API_KEY=your_key_here
```

키가 없거나 Gemini 호출이 실패하면 자동으로 템플릿 기반 `report.json`을 생성합니다.

Gemini SDK 패키지는 `google-genai`를 사용합니다.

Gemini system prompt는 `configs/mission.yaml`의 `gemini.system_prompt`에서 수정합니다.

## Dry Run

모델, ADB, Gemini key 없이 전체 파이프라인을 검증합니다.

```bash
python -m maicon.app.dry_run --mission-code TEST1234
```

또는:

```bash
python -m maicon.app.run_mission --mission-code TEST1234 --source local --dry-run --skip-gemini
```

## Local Image Test

이미지를 `data/local_inbox/`에 넣고 실행합니다.

```bash
python -m maicon.app.run_mission --mission-code LKUSDC8O --source local --dry-run
```

최신 이미지만 처리하려면:

```bash
python -m maicon.app.run_mission --mission-code LKUSDC8O --source local --latest-only --dry-run
```

## ADB Source

DJI 앱/스마트폰 앨범에서 이미지를 pull하는 흐름입니다. `configs/mission.yaml`의 `adb.shell_path`를 현장 기기 경로에 맞춥니다.

```bash
python -m maicon.app.run_mission --mission-code LKUSDC8O --source adb --dry-run
```

## Homography Calibration

대회장에서 기준 이미지를 촬영한 뒤 ArUco marker로 Homography를 저장합니다.

```bash
python -m maicon.app.calibrate_homography --image data/local_inbox/base.jpg
```

저장 위치 기본값:

```text
data/archive/homography_cache.json
```

## Server Send

`--send`가 있을 때만 실제 서버에 전송합니다. 기본 서버 URL은 `configs/mission.yaml`에 있습니다.

```bash
python -m maicon.app.run_mission --mission-code LKUSDC8O --source local --send
```

전송 방식:

```text
POST /dashboard_json
multipart/form-data
field name: file
content-type: application/json
```

## JSON Outputs

항상 아래 8개 파일명을 사용합니다.

```text
start.json
crater_detect.json
crater_count.json
runway_status.json
facility_status.json
uxo_detect.json
uxo_count.json
report.json
```

출력 위치:

```text
data/ai_outbox/
runs/<timestamp>/json/
```

## Model Files

모델은 나중에 대회장 데이터 수집/학습 후 아래 위치에 넣습니다.

```text
models/crater/best.pt
models/facility/best.pt
models/uxo/best.pt
```

경로, image size, confidence는 `configs/model_paths.yaml`에서 바꿉니다. 모델이 없거나 YOLO import가 실패하면 dummy detector로 자동 전환됩니다.

## On-Site Checklist

- `configs/mission.yaml`의 `mission_code` 또는 CLI `--mission-code` 확인
- 서버 URL과 네트워크 연결 확인
- `data/local_inbox` 또는 ADB 앨범 경로 확인
- ArUco marker ID와 `configs/field_map.yaml` 좌표 확인
- Homography calibration 실행
- 모델 파일 위치 확인
- `python -m maicon.app.dry_run --mission-code TEST1234` 성공 확인
- `--send` 없이 먼저 JSON 생성 확인
- 최종 실행 때만 `--send` 사용

## Troubleshooting

- ADB 없음: `adb`가 PATH에 있는지 확인하고, 현장에서는 local source로도 실행 가능하게 준비합니다.
- 이미지 없음: synthetic dummy image로 dry-run은 계속 진행됩니다.
- Homography 실패: cache가 있으면 cache를 쓰고, 없으면 image-size fallback으로 진행합니다.
- 모델 없음: dummy detector가 폭파구/시설물/불발탄 샘플 결과를 생성합니다.
- Gemini 실패: `GEMINI_API_KEY`가 없거나 API 오류가 나면 템플릿 보고서를 생성합니다.
- 서버 전송 실패: `data/failed/`와 `runs/<timestamp>/logs/pipeline.log`를 확인합니다.
