# teamaf BDA Pipeline

AI 기반 공군 비행기지 정찰 및 전투피해평가(BDA) 대회 준비용 Python 파이프라인입니다.

목표는 웹 UI나 별도 대시보드를 만드는 것이 아니라, 드론 이미지 입력부터 분석 결과 JSON 생성 및 서버 전송까지의 전체 흐름을 대회장에 가기 전에 모듈화된 형태로 준비하는 것입니다. 실전 실행은 모델 누락과 로드 실패를 즉시 오류로 처리하며, dummy 탐지와 synthetic 이미지는 전용 `dry_run` 진입점에서만 명시적으로 사용합니다.

## 현재 구조

```text
teamaf/
├─ bda_pipeline/          # 실제 실행 코드
│  ├─ app/                # mission, calibration, 학습, crop 준비, benchmark CLI
│  ├─ core/               # 공통 모델, 설정 로더, 로깅, 예외
│  ├─ io/                 # 이미지 수신, JSON 저장/전송, run archive
│  ├─ vision/             # ArUco, Homography, 좌표 변환, zone mapping
│  ├─ detectors/          # overview, UXO, 건물 검출, 시설 상태 분류
│  ├─ analysis/           # 탐지 결과를 대회 JSON 값으로 분석
│  ├─ reporting/          # JSON 생성, schema validation, Gemini 보고서
│  ├─ training/           # YOLO 모델 학습 파이프라인
│  └─ calibration/        # 카메라 calibration/undistort 사전 준비 로직
├─ configs/               # 현장 수정 중심 설정 파일
│  ├─ mission.yaml
│  ├─ field_map.yaml
│  ├─ class_map.yaml
│  ├─ model_paths.yaml
│  ├─ training.yaml
│  ├─ schemas/
│  └─ camera/             # DJI Neo2 camera profile 저장 위치
├─ data/
│  ├─ calibration/        # 카메라 calibration용 이미지/리포트
│  ├─ raw/                # 원본 드론 이미지
│  ├─ processed/          # undistort 등 중간 산출물
│  ├─ labeling/           # 라벨링 작업 공간
│  ├─ datasets/           # 학습 데이터셋 위치
│  ├─ local_inbox/        # local 이미지 입력
│  ├─ ai_outbox/          # 생성 JSON
│  ├─ sent/
│  ├─ failed/
│  └─ archive/
├─ models/                # 학습 완료 모델 best.pt
│  ├─ overview_fire/
│  ├─ overview_damage/
│  ├─ low_alt_hazards/
│  ├─ facility_building/
│  └─ facility_condition/
├─ docs/
│  └─ materials/          # 대회 참고 자료
├─ field_workbench/       # 서버 없이 기능별 학습/추론/정합 검증
├─ synthetic_yolo_generator/ # 런타임과 분리된 crater/fire/UXO 합성 도구
├─ runs/                  # 실행별 로그/백업
├─ scripts/
├─ tests/
├─ requirements.txt
├─ environment.yml        # 로컬 검증용
└─ pyproject.toml
```

초기 placeholder였던 `src/`와 중복 출력 폴더였던 `outputs/`는 제거했습니다. 이제 실제 개발과 실행의 중심은 `bda_pipeline/`입니다.

폴더별 상세 역할과 사전 준비 데이터 흐름은 `docs/project-structure.md`에 정리합니다.

## 설치 방식

### 대회장 방식: 가상환경 없이 직접 설치

실제 대회장에서는 가상환경을 못 쓴다는 조건을 반영했습니다. 대회장 PC에서는 기본 Python 환경에 바로 설치합니다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_competition_windows.ps1 -TorchCuda cu130
```

스크립트는 CUDA PyTorch를 먼저 설치한 뒤 루트 `requirements.txt`와 독립 합성 도구의 `synthetic_yolo_generator/requirements.txt`를 설치합니다. 마지막에는 CUDA tensor, NumPy/OpenCV native 연산, Pillow 이미지 입출력까지 검사합니다. `nvidia-smi`의 드라이버가 CUDA 13.0 wheel을 지원하지 않는 대회장 노트북이라면 `-TorchCuda cu126`으로 실행합니다. 설치 작업은 이 저장소 검증 과정에서 자동 실행하지 않으며 대회장 노트북에서만 직접 실행합니다.

환경 점검만 다시 실행하려면:

```powershell
python scripts/check_environment.py --require-cuda
```

루트 의존성은 실전 경로에서 직접 사용하는 패키지만 명시합니다. `torchvision`은 별도 ResNet 구현 때문이 아니라 Ultralytics classification의 `ImageFolder`, 학습 transform, 검증/추론 crop 처리가 요구하는 PyTorch 영상 구성요소이므로 유지합니다. 프로젝트 코드가 직접 사용하지 않는 `pydantic` pin은 제거했으며, Gemini SDK가 필요로 하면 전이 의존성으로 설치됩니다. 합성 도구의 Pillow 등은 독립 requirements에만 둡니다.

### 로컬 개발/검증 방식: 현재는 conda 사용 가능

현재 로컬에서는 격리된 conda 환경에서 검증합니다.

```bash
conda env create -f environment.yml
conda activate airbase-bda
python scripts/check_environment.py
```

이미 만들어둔 기존 환경을 계속 쓴다면:

```bash
conda activate airbase-bda
python -m pip install -r requirements.txt
python -m pip install -r synthetic_yolo_generator/requirements.txt
python scripts/check_environment.py
```

## 환경변수

Gemini API key는 코드에 넣지 않습니다. 로컬 `.env` 또는 환경변수로만 설정합니다.

```text
GEMINI_API_KEY=your_key_here
```

Gemini system prompt는 `configs/mission.yaml`의 `gemini.system_prompt`에서 수정합니다. 키가 없거나 API 호출이 실패하면 템플릿 기반 `report.json`으로 자동 fallback합니다.

## 실행 흐름

실전 진입점은 `run_live_mission.bat`이며 실제 orchestration은 `bda_pipeline.app.run_mission`의 event pipeline이 담당합니다.

```text
1. 첫 확인: mission code로 start.json만 생성·검증·동기 전송 시도. 실패는 경고하고 계속 진행
2. 두 번째 확인: strict preflight, 영구 overview 기준맵 로딩, 5개 모델 warm-up
3. local 또는 ADB source의 새 이미지를 감시해 FIFO queue에 저장
4. ArUco marker 수와 pending facility target으로 overview/geolocate/close-up route 결정
5. overview는 4마커 직접 Homography 또는 2-3마커 SIFT 복구 후 FA ROI 6개를 한 번 crop
6. 같은 crop batch를 overview_fire와 overview_damage에 입력해 `fire > destroy > normal`로 결합
7. RW/TW 저고도는 SIFT/MAGSAC 정합 후 low_alt_hazards SAHI를 한 번 실행
8. 저고도 bbox를 world coordinate와 RW/TW polygon으로 변환하고 MissionState에 병합
9. 시설 근접샷은 building 검출 후 선택 crop을 facility_condition으로 분류
10. 규칙 기반 template과 비동기 Gemini 보고서를 schema 검증하고 변경된 JSON만 전송
11. 모델 누락/로드 실패는 오류 종료하며 synthetic/dummy는 전용 dry_run에서만 사용
12. runs/<timestamp>/에 입력, trace, JSON, 상세 로그와 단계별 timing 백업
```

## YAML 기반 실행

실행 방식은 `configs/mission.yaml`의 `execution`에서 관리합니다. 평소에는 긴 CLI 옵션을 입력하지 않습니다.

```yaml
mission:
  mission_code: "LKUSDC8O"
execution:
  mode: "event"
  source: "local"
  watch: true
  send: true
  max_images: 0
  latest_only: false
  poll_sec: 2
  skip_gemini: false
  skip_validation: false
  debug: false
```

대회 직전에는 `mission.mission_code`와 `execution.send: true`를 반드시 확인합니다. 실전 실행은 저장소 루트의 `run_live_mission.bat`을 더블클릭합니다.

```powershell
.\run_live_mission.bat
```

`run_mission.bat` 또는 `python -m bda_pipeline.app.run_mission`은 일반 실행과 점검용 진입점입니다. 두 단계 확인 없이 바로 runtime을 시작할 수 있으므로 실전 운영에는 `run_live_mission.bat`을 사용합니다.

우선순위는 `CLI override > configs/mission.yaml > 코드 기본값`입니다. `--dry-run`, `--no-watch`, `--batch-mode` 같은 CLI 옵션은 현장 점검이나 긴급 override에만 사용합니다.

## Dry Run

모델, ADB, Gemini key 없이 전체 파이프라인을 검증합니다.

```bash
python -m bda_pipeline.app.dry_run --mission-code TEST1234
```

`run_mission` 운영 경로에서는 dummy를 허용하지 않습니다. 모델 없는 종단간 검증은 반드시 위 `bda_pipeline.app.dry_run`을 사용합니다.

## 실행 단계 로그와 실제 추론 Trace

CLI와 `runs/<실행시각>/logs/pipeline.log`에는 모든 주요 단계가 동일한
`[FLOW]` 형식으로 기록됩니다. 시작 로그에는 `started_at`, 완료·실패
로그에는 동일한 시작 시각과 `elapsed`가 포함됩니다.

```text
[FLOW] stage=low_alt_registration status=start image=... started_at=...
[FLOW] stage=low_alt_registration status=done image=... started_at=... elapsed=0.842s inliers=...
```

실제 모델을 사용하는 event 실행은 `--send` 여부와 관계없이 다음 한
폴더에 전체 이미지 처리 과정을 시간순으로 보존합니다.

```text
runs/<실행시각>/trace/
├─ 0000_reference_00_raw.jpg
├─ 0000_reference_02_aruco.jpg
├─ 0000_reference_10_bev.jpg
├─ <image_id>_00_raw.jpg
├─ <image_id>_01_preprocessed.jpg
├─ <image_id>_02_aruco.jpg
├─ <image_id>_10_overview_bev.jpg
├─ <image_id>_20_*_predictions.jpg
├─ <image_id>_21_*_predictions.json
├─ <image_id>_30_*_crop_*.jpg
├─ <image_id>_90_final_map.jpg
└─ <image_id>_99_stages.json
```

- overview trace에는 ArUco, Homography/BEV, FA ROI 입력 crop, 클래스별 확률,
  accepted 여부와 누적 MAP 결과가 남습니다.
- low-alt trace에는 SIFT/MAGSAC 품질, 현재 사진 footprint, SAHI bbox,
  confidence, zone, threshold/zone 거절 사유와 누적 MAP 결과가 남습니다.
- facility trace에는 diagnostic building 후보 전체, 최종 선택 bbox,
  classification 입력 crop과 `damage/normal` 전체 확률이 남습니다.
- `diagnostic_conf` 이상이지만 최종 class threshold 미만인 bbox는 주황색
  `below_threshold`로만 기록하며 임무 상태와 JSON에는 반영하지 않습니다.
- 명시적 dummy 진입점인 `bda_pipeline.app.dry_run`은 실제 예측으로 오해하지
  않도록 `trace/`를 만들지 않습니다.

기본 diagnostic floor는 building과 low-alt hazards 모두 `0.10`이며
`configs/model_paths.yaml`에서 조절합니다. `pipeline.save_run_trace: false`로
운영 trace를 끌 수 있지만 현장 threshold 조정 전에는 기본값 `true`를 권장합니다.

## Local Image Test

이미지를 `data/local_inbox/`에 넣고 실행합니다.

```bash
python -m bda_pipeline.app.run_mission --mission-code LKUSDC8O --source local --dry-run
```

최신 이미지만 처리하려면:

```bash
python -m bda_pipeline.app.run_mission --mission-code LKUSDC8O --source local --latest-only --dry-run
```

## ADB Source

DJI/스마트폰 앨범에서 이미지를 pull하는 흐름입니다. `configs/mission.yaml`의 `adb.shell_path`를 현장 기기 경로에 맞춥니다.

```bash
python -m bda_pipeline.app.run_mission --mission-code LKUSDC8O --source adb --dry-run
```

## Event Mode: Overview / Low-Alt 자동 라우팅

기존 batch 흐름도 유지되지만, 현재 `configs/mission.yaml` 기본 실행 설정은 새 사진을 계속 감시하는 event mode입니다.

- `event mode`: 실전용 상태 기반 실행입니다. inbox를 계속 감시하고 사진마다 route를 결정하며, 누적 `MissionState`가 실제로 달라진 JSON만 다시 보냅니다.
- `batch mode`: 오프라인 점검용 일회성 실행입니다. 시작 시 모은 이미지 전체를 같은 분석 흐름으로 처리한 뒤 8개 JSON을 한 번에 생성·전송하고 종료합니다. 이미지 도착 순서에 따른 시설 확인샷 상태는 사용하지 않습니다.

두 모드는 동시에 실행되지 않습니다. 실제 대회는 event mode를 기준으로 합니다.

event mode는 첫 overview에서 `facility_status.json`만 초기 전송합니다. 첫 유효 RW/TW 저고도 분석부터 UXO/폭파구 baseline, 활주로 길이와 보고서를 만들고 이후 저고도 폭파구/가용 길이가 바뀔 때 보고서를 갱신합니다. 저고도 분석 없이 종료하면 0개나 전체 길이를 추정 전송하지 않고 임무 불완전으로 처리합니다. Gemini는 별도 worker에서 실행되므로 API 지연 중에도 다음 사진을 처리합니다.

자세한 좌표계, BEV map, low-alt Homography, undistort 사용 원칙, 현재 코드 구조, 목표 운영 시나리오, 구현 커버리지는 `docs/pipeline-design.md`에 계속 추적합니다.

실전 설정은 `mission.yaml`의 `execution.mode`, `source`, `watch`, `send`를 사용합니다. CLI로 일시적으로 덮어써야 할 때만 `--event-mode --watch --send`를 지정합니다.

local watch mode는 `data/local_inbox`를 계속 감시합니다. 파일 크기와 수정 시각이 설정된 횟수만큼 연속으로 같아야 완성된 이미지로 인정하며, `.part` 파일은 처리하지 않습니다. 여러 이미지가 한 번에 들어오면 감시 스레드가 모두 FIFO queue에 넣고 `EventMissionPipeline.process_image()` 라우터가 한 장씩 순서대로 처리합니다. 추론 중에도 감시는 계속됩니다.

```yaml
event_pipeline:
  watcher:
    stable_polls: 2
    queue_size: 0  # 0이면 queue 크기 제한 없음
    ignore_existing_on_start: true
```

감시 종료 조건인 `max_images`는 `execution.max_images`에 있습니다. 실전 설정에서 `0`은 이미지 개수 제한이 없다는 뜻입니다. 기본 `deadline_policy: monitor_only`에서는 `start.json` 전송 후 172초에 자동 종료하지 않고 Ctrl+C까지 계속 감시합니다. 시작 시각 기준 자동 종료가 실제로 필요할 때만 `deadline_policy: start_json`으로 명시적으로 바꿉니다.

watch mode에서는 `--latest-only`를 지정해도 사진 유실 방지를 위해 모든 새 이미지를 처리합니다. 프로그램을 다시 시작했을 때 이전 파일을 무시하려면 `ignore_existing_on_start: true`로 설정합니다.

event mode의 판단 기준은 단순하게 유지합니다.

```text
새 이미지 수신
-> 원본 이미지 전처리 (camera profile/undistort 미사용)
-> ArUco 예상 ID 4개 검출
   -> 직접 ArUco Homography overview pipeline
-> ArUco 예상 ID 2-3개 검출
   -> 영구 기준 BEV에 SIFT/MAGSAC으로 복구하는 overview pipeline
-> overview pipeline
      -> H_overview_to_map 계산
      -> BEV map 생성
      -> FA-01~FA-06 중심의 80x80cm ROI 6개 crop
      -> 6개 crop을 overview_fire YOLO26n-cls에 batch 1회 입력
      -> 같은 crop을 overview_damage YOLO26n-cls에 batch 1회 입력
      -> `fire > destroy > normal`로 결합해 facility_status 갱신
      -> 첫 현재 overview의 fire crop 중 하나라도 confidence 기준 미달이면 전체를 거부하고 재촬영
-> ArUco 예상 ID 0-1개
   -> 시설 근접샷 target이 예약되어 있으면
      -> 단일 클래스 building YOLO로 화면의 건물들을 검출
       -> 이미지 중앙을 포함하거나 중앙에 가장 가까운 건물 bbox 하나를 선택하고 그대로 crop 생성
       -> 검출 0개면 이미지 중앙 60% crop 사용
       -> crop을 종횡비 보존 정사각형 padding 처리
       -> padded crop을 YOLO26n-cls normal/damage 2분류에 입력
      -> damage일 때만 해당 FA state를 destroy로 올리고 JSON 전송
      -> 기존 overview fire 상태는 destroy/normal로 낮추지 않음
   -> 예약이 없으면 geolocation pipeline
      -> 첫 기준 BEV map이 없으면 이미지를 거부하고 overview 재촬영 요구
      -> SIFT + USAC_MAGSAC으로 H_low_to_map 계산
      -> 정합 실패면 detector를 실행하지 않고 geo_failed 기록
      -> 이미지 중심이 FA이면 다음 비-overview 이미지 1장을 근접샷으로 예약
      -> 이미지 중심이 RW/TW이면 low_alt_hazards SAHI를 한 번 실행
      -> UXO 중심과 폭파구 중심/네 모서리를 같은 H_low_to_map으로 변환
      -> RW/TW 내부 UXO/폭파구만 누적하고 활주로 길이 및 관련 JSON 갱신
```

중요한 구분:

- overview 이미지는 MAP 안쪽 네 귀퉁이의 ArUco를 검출하고, 각 마커의 중심이 아니라 전체 마커 중심에서 바깥 방향인 모서리를 MAP 경계로 사용해 실제 BEV map을 만듭니다.
- DJI Neo 2 원본 사진은 최대 4000x3000이고, overview flow는 기본 scale 10에서 실제 5000x4000(width x height) 배열로 warp/resample합니다. 좌표만 가상으로 붙이는 방식이 아니며, 확대된 픽셀이 새로운 원본 디테일을 만들지는 않습니다.
- low-alt 이미지는 통합 hazard YOLO 전에 BEV로 펴지 않습니다. 작은 객체가 보간으로 흐려질 수 있기 때문입니다.
- low-alt에서 Homography는 YOLO 결과 bbox 중심을 전체 map 좌표로 보내기 위한 좌표 변환용입니다.
- 실전 event mode는 원본 이미지를 그대로 사용합니다. camera profile 파일이나 checkerboard 촬영은 필요하지 않습니다.
- SAHI는 여러 원본 사진을 한 batch로 묶는 의미가 아니라, 한 원본 이미지를 겹치는 tile로 자른 뒤 tile들을 GPU batch로 추론하는 방식입니다.
- UXO 3종과 폭파구 3종은 `event_pipeline.sahi_low_alt_hazards`의 단일 SAHI 추론을 공유합니다. 시설 근접샷은 full-frame building detection 후 선택 crop을 classification하며 SAHI를 사용하지 않습니다.
- 저고도 SAHI 타일의 중복 bbox는 같은 클래스끼리만 IOS 0.45 이상일 때 병합합니다. 서로 다른 hazard class의 겹친 예측은 별도 후보로 유지합니다.
- UXO cluster는 여러 사진에서 반복 검출된 동일 불발탄의 관측 묶음입니다. 미검출 사진은 기존 cluster를 삭제하지 않으며, zone마다 최대 1개 cluster만 유지합니다.
- 전체-map/저고도 SIFT 특징 수와 MAGSAC threshold는 `event_pipeline` 설정에서 조절합니다.

여러 원본 사진은 FIFO queue에서 한 장씩 라우팅합니다. 영구 기준 이미지 73번의 BEV와 SIFT/FLANN cache는 runtime 준비 단계에서 한 번 생성하고 임무 중 교체하지 않습니다. 현재 overview는 그 좌표계로 일시적으로 warp한 뒤 화재와 파손을 분류합니다. 저고도 사진은 CPU SIFT가 먼저 위치를 확정해야 하므로 순차 실행하고, 그 결과에 따라 hazard 또는 시설 GPU flow를 실행합니다. 이미지 감시 스레드는 추론 중에도 다음 파일을 계속 queue에 적재합니다.

## Homography Calibration

대회장에서 기준 이미지를 촬영한 뒤 ArUco marker로 Homography를 저장합니다.

```bash
python -m bda_pipeline.app.calibrate_homography --image data/local_inbox/base.jpg
```

저장 위치:

```text
data/archive/homography_cache.json
```

## 이미지 전처리

실제 mission pipeline은 DJI 원본 사진을 그대로 사용합니다. checkerboard 촬영, camera profile 생성, lens undistort는 운영 준비 항목이 아니며 `configs/mission.yaml`에도 profile 경로가 없습니다.

렌즈 보정을 별도 실험할 때 사용할 수 있도록 calibration/undistort 유틸리티는 선택 도구로만 남겨 두었습니다. 이 도구의 결과는 기본 mission pipeline에 자동 적용되지 않습니다.

## 모델 학습

모델 학습 파이프라인은 대회 시작 전 데이터 수집/라벨링 이후에만 독립적으로 실행하는 사전 준비 도구입니다. `run_mission` 메인 파이프라인은 학습 코드를 import하거나 호출하지 않습니다. 메인 파이프라인은 오직 `models/*/best.pt`에 이미 저장된 모델 파일을 읽어 추론만 수행합니다.

학습 설정은 `configs/training.yaml`에 있습니다. 기본 데이터셋 위치는 아래와 같습니다.

```text
data/datasets/overview_fire/
data/datasets/overview_damage/
data/datasets/low_alt_hazards/data.yaml
data/datasets/facility_building/data.yaml
data/datasets/facility_condition/
```

`low_alt_hazards`, `facility_building`은 일반적인 Ultralytics detection 형식을 사용합니다.

```text
dataset/
├─ data.yaml
├─ images/
│  ├─ train/
│  └─ val/
└─ labels/
   ├─ train/
   └─ val/
```

학습 시작 전 `data.yaml`의 `names` 순서를 `configs/class_map.yaml`과 비교합니다. 순서가 다르면 class ID가 잘못 해석될 수 있으므로 학습을 중단합니다.

`overview_fire`, `overview_damage`, `facility_condition`은 classification 폴더 구조를 사용합니다. Ultralytics `ImageFolder`가 폴더명을 알파벳순으로 ID에 매핑하므로 런타임은 각각 `fire1=0, fire2=1, nonfire=2`와 `damage=0, normal=1` 순서를 검사합니다.

```text
data/datasets/overview_fire/
├─ train/{fire1,fire2,nonfire}/
├─ val/{fire1,fire2,nonfire}/
└─ crop_manifest.json
```

```text
data/datasets/overview_damage/
├─ train/{damage,normal}/
├─ val/{damage,normal}/
└─ crop_manifest.json
```

```text
data/datasets/facility_condition/
├─ train/
│  ├─ damage/
│  └─ normal/
└─ val/
   ├─ damage/
   └─ normal/
```

고고도 원본/BEV manifest에서 실전과 동일한 건물별 화재 crop을 만들려면:

```bash
python -m bda_pipeline.app.prepare_overview_fire_crops \
  --manifest data/labeling/dataset1_overview_fire/manifest.json \
  --mode labeled \
  --out data/datasets/overview_fire \
  --config configs/mission.yaml
```

manifest의 각 항목은 `image`, `group_id`, `input_space(raw_overview|bev)`, `fire_zones`를 포함합니다. 라벨이 없으면 `--mode unlabeled`로 FA-01~FA-06 crop을 먼저 만든 뒤 사람이 검수합니다. 같은 `group_id`의 여섯 crop과 같은 배경의 합성 장면은 항상 같은 split에 들어갑니다.

시설 데이터는 다음 두 단계를 섞지 않습니다.

1. Roboflow 등에서 근접 원본에 보이는 모든 건물을 단일 클래스 `building` bbox로 라벨링하고 `facility_building` detector를 먼저 학습합니다.
2. 학습된 detector로 원본을 추론해 운영과 동일한 중앙 포함/최근접 bbox 1개만 저장합니다. 검출 bbox는 확장하지 않고 정사각형 padding만 적용하며, 사람이 그 **crop 자체**를 `damage/normal`로 분류하여 `facility_condition` 데이터셋을 만듭니다.

아직 정상/파손 라벨을 붙이지 않은 원본에서 2단계 검수용 crop을 만들려면:

```bash
python -m bda_pipeline.app.prepare_facility_crops \
  --source data/datasets/facility_building \
  --mode unlabeled \
  --out data/labeling/dataset3_damage_only \
  --config configs/mission.yaml
```

train/valid/test 입력 경로와 무관하게 모든 결과는 `data/labeling/dataset3_damage_only/raw/` 한 폴더에 저장되고, 선택 근거는 `crop_manifest.json`에 기록됩니다. 원본 한 장마다 운영과 동일한 `center_nearest` bbox crop이 정확히 한 장 생성됩니다. 사람이 crop을 검수해 최종적으로 `data/datasets/facility_condition/{train,val}/{damage,normal}`에 배치합니다.

새 원본만 추가할 때는 사진을 `data/labeling/dataset3_damage_only/incoming/`에 넣고 아래처럼 append 모드로 실행합니다. 기존 raw crop과 manifest 기록은 유지되며 새 사진당 crop 한 장만 추가됩니다.

```bash
python -m bda_pipeline.app.prepare_facility_crops \
  --mode unlabeled \
  --source data/labeling/dataset3_damage_only/incoming \
  --out data/labeling/dataset3_damage_only \
  --config configs/mission.yaml \
  --append
```

Roboflow folder-format으로 `damage/normal` 분류를 마친 export는 아래 명령으로 학습 데이터셋을 만듭니다. 기존 `facility_condition` 데이터셋과 cache는 새 데이터 검증 후 원자적으로 교체되고, seed 42의 클래스 층화 무작위 70/15/15 분할과 `dataset_manifest.json`이 생성됩니다.

```bash
python -m bda_pipeline.app.prepare_facility_condition_dataset \
  --source data/labeling/dataset3_damage_only/labeled \
  --out data/datasets/facility_condition \
  --seed 42 \
  --replace
```

현재 확정된 시설 데이터셋 구성, 학습 설정, 검증 성능, 최종 weight checksum은 [docs/facility-models.md](docs/facility-models.md)에 기록합니다. 대용량 이미지와 `runs/`는 로컬에 보관하고 Git에는 상대경로 dataset manifest와 배포용 `models/*/best.pt`만 포함합니다.

학습용 crop 생성기와 실제 임무의 `facility_closeup` 파이프라인은 모두 중앙을 포함하는 bbox를 우선하고, 없으면 bbox 영역이 중앙에 가장 가까운 후보 1개만 사용합니다. 중앙을 포함하는 후보가 여러 개면 bbox 중심 거리, confidence, 면적 순으로 결정합니다. 예를 들어 800x500 crop은 원본 픽셀을 바꾸지 않고 위아래에 여백을 나눠 넣어 800x800으로 만든 뒤 classifier가 512x512로 입력을 맞춥니다. `pad_value: 114`는 검정/흰색보다 경계 대비가 작고 가짜 건물 무늬를 만들지 않는 중립적인 기본값입니다. 학습과 추론은 반드시 같은 bbox 선택, padding, `imgsz`를 사용합니다.

학습 계획만 확인:

```bash
python -m bda_pipeline.app.train_models --task overview_fire --dry-run --skip-data-check
python -m bda_pipeline.app.train_models --task overview_damage --dry-run --skip-data-check
python -m bda_pipeline.app.train_models --task low_alt_hazards --dry-run --skip-data-check
python -m bda_pipeline.app.train_models --task facility_building --dry-run --skip-data-check
python -m bda_pipeline.app.train_models --task facility_condition --dry-run --skip-data-check
```

특정 모델만 학습:

```bash
python -m bda_pipeline.app.train_models --task overview_fire --data-path data/datasets/overview_fire
python -m bda_pipeline.app.train_models --task overview_damage --data-path data/datasets/overview_damage
python -m bda_pipeline.app.train_models --task low_alt_hazards --data-path data/datasets/low_alt_hazards/data.yaml
python -m bda_pipeline.app.train_models --task facility_building --data-path data/datasets/facility_building/data.yaml
python -m bda_pipeline.app.train_models --task facility_condition --data-path data/datasets/facility_condition
```

운영 모델은 5개입니다. 현장에서는 데이터셋 검수 후 각각 실행하는 방식을 권장합니다. `--task all`은 비교 실험용 `overview_fire_binary`까지 포함하므로 운영 5개만 재학습하려면 위 명령을 개별 실행합니다.

```bash
python -m bda_pipeline.app.train_models --task all
```

학습이 끝나면 각 모델의 `best.pt`가 자동으로 아래 위치에 복사됩니다.

```text
models/overview_fire/best.pt
models/overview_damage/best.pt
models/low_alt_hazards/best.pt
models/facility_building/best.pt
models/facility_condition/best.pt
```

`overview_fire`는 건물 종류나 zone을 학습하지 않고 세 시각 클래스를 분류합니다.

```yaml
0: fire1
1: fire2
2: nonfire
```

`overview_damage`는 같은 crop을 `damage/normal`로 분류합니다. runtime은 두 결과를 `fire > destroy > normal` 순서로 결합합니다.

`low_alt_hazards` 클래스는 `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big` 순서입니다. 폭파구의 `small/medium/big`은 모델 클래스에서 직접 결정하며 world bbox 면적은 진단 metadata로만 기록합니다. 고고도 overview는 5000x4000 BEV의 고정 ROI 여섯 장을 batch classification하고 같은 BEV를 저고도 정합 기준 map으로 사용합니다.

그 뒤 `configs/model_paths.yaml`의 경로를 그대로 두면 추론 파이프라인이 해당 모델을 사용합니다.

현재 입력 크기는 overview fire/damage classifier `512`, low-alt hazards `1024`, building detector `640`, condition classifier `512`입니다. 두 번째 실전 확인 뒤 5개 resident 모델을 실제 입력 형태로 warm-up합니다.

5개 모델을 임무 중 교체하지 않는 이유는 실제 VRAM 위험이 작은 resident weight보다 UXO `1024 x 1024` tile activation에 있기 때문입니다. overview를 내렸다가 저고도/후속 overview마다 다시 로드하면 SSD 읽기, CUDA 이동, warm-up 지연과 복구 분기가 추가됩니다. 따라서 기본은 resident-all로 유지하고, 실제 대회 GPU에서 측정했을 때만 phase unload를 검토합니다.

4000x3000 저고도 사진은 20% overlap 기준 약 20개 tile로 나뉘며 원본 전체가 4000x3000 tensor로 GPU에 들어가지는 않습니다. batch 4는 한 번에 최대 네 tile을 처리하고, CUDA OOM이면 같은 사진을 batch 2, 1로 자동 재시도합니다. 작은 UXO에 도움이 적은 추가 full-frame pass는 끕니다. batch 1에서도 OOM이면 저정밀 full-frame 결과로 조용히 대체하지 않고 해당 사진을 실패 처리해 state 오염을 막습니다.

## 모델별 실전 추론 점검

전체 mission을 실행하지 않고 모델 하나만 GPU에 로드해, 실전과 같은 전처리와 추론 결과를 확인할 수 있습니다.

```bash
python -m bda_pipeline.app.benchmark_model --task overview_fire --images data/venue_validation/overview_fire
python -m bda_pipeline.app.benchmark_model --task low_alt_hazards --images data/datasets/low_alt_hazards/images/val
python -m bda_pipeline.app.benchmark_model --task facility_building --images data/datasets/facility_building/images/val
python -m bda_pipeline.app.benchmark_model --task facility_condition --images data/datasets/facility_condition/val
python -m bda_pipeline.app.benchmark_model --task facility_closeup --images data/labeling/facility_closeup_test
```

- `overview_fire`: 원본 이미지 → 4마커 ArUco 또는 2-3마커 SIFT 복구 → 5000x4000 BEV → FA ROI 6개 → fire1/fire2/nonfire batch classification
- `low_alt_hazards`: 원본 이미지 → 실전 SAHI 설정 → UXO/폭파구 통합 YOLO
- `facility_building`: 원본 이미지 → full-frame building detection
- `facility_condition`: 입력 crop → 정사각형 padding → normal/damage classification과 클래스별 확률
- `facility_closeup`: 원본 이미지 → building 검출 → 중앙 포함/최근접 bbox crop 또는 중앙 60% fallback → 정사각형 padding → classification

라우터와 SIFT는 어떤 모델을 실행할지 결정하는 단계이므로 모델 단독 점검에서는 제외합니다. benchmark의 첫 `inference_sec`에는 model load와 CUDA 초기화가 포함됩니다. 실전 launcher는 `start.json` 전송 후 두 번째 확인에서 5개 weight를 각각 1회 warm-up하므로 첫 임무 사진에는 이 초기화 시간을 포함하지 않습니다.

결과는 `runs/model_benchmarks/<timestamp>_<task>/`의 `benchmark.json`, `annotated/`, overview의 경우 `bev/`와 `crops/`에 저장됩니다. 콘솔에는 이미지별 전처리 시간과 batch 추론 시간이 즉시 표시됩니다.

학습, 모델별 추론, ArUco/BEV, 저고도 SIFT 위치, UXO 전체-map 좌표, 촬영 라우팅, UXO dataset tiling을 전체 파이프라인과 분리해 단계별로 확인하려면 [field_workbench/README.md](field_workbench/README.md)를 사용합니다. 이 도구들은 서버나 MissionState를 실행하지 않고 annotated 이미지와 JSON 결과만 저장합니다.

합성 데이터가 필요할 때는 [synthetic_yolo_generator/README.md](synthetic_yolo_generator/README.md)의 독립 도구를 사용합니다. 고고도 생성기는 bbox label 대신 BEV 장면과 legacy `fire_zones` manifest를 만들며, 공통 crop 준비 도구는 이를 `fire1/nonfire` crop으로 변환합니다. `fire2`는 명시적인 `fire_labels` 또는 수동 라벨이 필요합니다. 저고도 생성기는 UXO/폭파구 6-class detection 형식을 유지합니다.

### 현장 overview 화재 recall 검증

화재는 현재 구조대로 overview 모델에서만 판정합니다. 대회장 연습 사진을 촬영한 뒤 예시 manifest를 복사해 각 사진의 실제 화재 시설 구역을 기록합니다. 경로는 manifest 파일 위치를 기준으로 해석됩니다.

```powershell
Copy-Item configs/fire_validation_manifest.example.json configs/fire_validation_manifest.json
python -m bda_pipeline.app.validate_overview_fire --config configs/venue.yaml --manifest configs/fire_validation_manifest.json --min-recall 0.99 --min-precision 0.95 --max-uncertain-rate 0
```

이 명령은 실전과 동일한 `원본 이미지 → ArUco → 5000x4000 BEV → FA ROI crop → classification` 경로를 사용하고 zone별 TP/TN/FP/FN, recall, precision, F1, specificity와 uncertain 비율을 기록합니다. 모든 사진 처리, recall 0.99, precision 0.95, uncertain 0개를 만족해야 배포 기준을 통과합니다.

## Server Send

`--send`가 있을 때만 실제 서버에 전송합니다. 일반 `run_mission` 실전 모드는 event/watch, JSON schema 검증, 회차 격리를 강제합니다. `run_live_mission.bat`은 첫 확인에서 `start.json`만 먼저 보내고, 두 번째 확인 뒤 모델 weight 5개, NumPy/OpenCV native 연산, CUDA, 클래스 순서, 8개 JSON schema를 preflight합니다. 이 단계가 실패하면 감시와 추론을 시작하지 않습니다.

대회장에서는 먼저 예시 설정을 복사하고 배정값만 바꿉니다.

```powershell
Copy-Item configs/venue.example.yaml configs/venue.yaml
```

수정할 값은 mission code, 서버 URL/multipart field, 사진 수신 폴더 또는 ADB, 모델 weight 5개 경로입니다. 운영 pipeline은 camera profile을 요구하지 않습니다. 저고도 모델 클래스와 공식 대시보드 전송값은 모두 `missile`을 사용합니다. `facility_status`의 시설 식별 key는 `zone`입니다.

### 수동 JSON 생성 및 전송

공식 템플릿과 필드 설명은 `docs/json-report-templates.txt`에 정리돼 있습니다. 대화형으로 전송 정보를 입력해 8개 JSON을 생성하려면 다음 명령을 사용합니다.

```powershell
python -m bda_pipeline.app.send_manual_report
```

검증을 통과한 JSON을 팀 코드별 테스트 주소로 전송하려면 `--send`를 추가합니다. 실제 POST 직전에 한 번 더 확인하며, 자동 실행에서는 `--yes`로 확인을 생략할 수 있습니다.

```powershell
python -m bda_pipeline.app.send_manual_report --send
python -m bda_pipeline.app.send_manual_report --input manual_input.json --send --yes
```

실제 전송 전에 서버 TCP를 포함한 사전 점검을 실행합니다. TCP 점검은 서버까지 연결 가능한지만 확인하고 JSON을 전송하지 않습니다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/preflight_competition.ps1
```

통과 후 실전 실행:

```powershell
.\run_live_mission.bat
```

실전 기본값은 Gemini를 사용합니다. `GEMINI_API_KEY`와 SDK가 없으면 두 번째 확인 뒤 preflight가 실패하며, 2단계 launcher에서는 `start.json` 전송 시도가 이미 끝난 상태일 수 있습니다. 보고서 호출은 이미지 처리와 분리되어 있어 API가 느려도 다음 사진 정합·추론은 계속되고, 호출 실패 시에는 이미 검증된 template 보고서가 유지됩니다.

180초 사람 조종 촬영 순서는 다음과 같습니다.

1. 이륙 후 ArUco 4개가 모두 보이는 고고도 overview를 먼저 촬영하는 것을 권장합니다. 영구 기준맵이 이미 로드되어 저고도 정합 자체는 가능하지만, 현재 임무의 시설 상태는 첫 현재 overview가 성공해야 초기화됩니다.
2. 활주로/유도로를 저고도로 겹치게 촬영합니다. 미탐 구역은 같은 구역을 다시 촬영해도 기존 양성 탐지를 지우지 않고 더 좋은 관측으로 갱신합니다.
3. 파손 의심 건물 바로 위에서 수직 위치 확인샷을 촬영합니다.
4. 이어서 같은 건물의 파손 부분 근접샷을 촬영합니다. 위치 확인샷 다음의 첫 비-overview 사진이 해당 건물 근접샷으로 연결됩니다.
5. 시설 판정이 안 되면 같은 건물에서 `수직 위치 확인샷 → 파손 부분 근접샷` 두 장을 다시 촬영합니다. UXO 미탐 구역도 재방문해 다시 촬영합니다.

`start.json` 요청 시점과 첫 사진/첫 overview 도착 경과 시간은 timing에 기록합니다. 다만 `start.json`은 준비 중 전송될 수 있으므로 기본 `monitor_only` 정책은 172초에 사진 소비를 중단하지 않습니다. 사람이 180초 비행을 마치고 마지막 선택 사진까지 전달한 뒤 Ctrl+C로 종료하면 pending JSON과 Gemini 결과를 제한 시간 동안 flush합니다. 규정상 시작 요청 기준 자동 종료가 확정된 경우에만 `start_json` 정책과 `finalize_reserve_sec`를 사용합니다.

대시보드 서버가 응답하지 않을 때 한 요청은 timeout/retry 동안 기다릴 수 있지만, 실전 event mode에서는 전송을 별도 우선순위 worker가 담당합니다. 따라서 서버 Wi-Fi 단절, 서버 과부하, 잘못된 주소처럼 대시보드 네트워크가 멈춰도 이미지 정합·추론은 계속되며 전송할 JSON은 queue와 outbox에 남습니다. `start.json`은 첫 확인에서 동기 전송을 시도하지만, 수신 실패나 `ignored` 응답은 오류 로그만 남기고 두 번째 확인과 로컬 임무 처리를 허용합니다.

전송 방식:

```text
POST http://192.168.250.2:8080/<MISSION_CODE>
multipart/form-data
field name: file
content-type: application/json
```

현재 기본 임무코드 `ZTK6YTZL`에서는 실제 전송 주소가 `http://192.168.250.2:8080/ZTK6YTZL`로 해석됩니다. 대시보드 확인 화면은 `http://192.168.250.2:8080/main/`입니다.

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

## 현장 수정 포인트

- `configs/venue.yaml`: 선택적인 로컬 override 파일. `venue.example.yaml`에서 복사해 mission code, 서버, 수신 경로를 수정
- `configs/mission.yaml`: 공통 event routing, timeout/retry, SAHI, Gemini 기본 정책
- `configs/field_map.yaml`: ArUco ID, 경기장 크기, RW/TW/FA polygon
- `configs/class_map.yaml`: 클래스 이름, 시설 상태 우선순위, crater size 기준
- `configs/model_paths.yaml`: 모델 경로, imgsz, FP16/장치, 클래스별 confidence threshold
- `configs/training.yaml`: 데이터셋 경로, epochs, batch, pretrained model
- `configs/schemas/`: 대회 JSON schema가 바뀌면 여기부터 수정
- `configs/samples/`: 정식 key/enum을 사용하는 8개 검증용 JSON 예시

## Troubleshooting

## Overview fire parity note

Mission startup permanently loads the four-marker image at
`data/reference/overview/DJI_20260714155146_0073_D.JPG` for geometry and SIFT
features only. Its historical fire state is ignored. A current top view with
four markers uses ArUco, while one with two or three expected markers uses
overview SIFT recovery and the same six-crop fire and damage classifiers. Fewer
than two markers never trigger this recovery path. Dataset preparation, timed inference,
and event-mode inference share `configs/mission.yaml`, `FacilityRoiCropper`,
the overview classifiers, and `overview_recovery.py`.

- ADB 없음: `adb`가 PATH에 있는지 확인하고, local source로도 실행 가능하게 준비합니다.
- batch dry-run에서 입력 이미지가 전혀 없음: 명시적으로 synthetic dummy image를 생성합니다.
- mission 이미지 파일 손상/디코딩 실패: synthetic으로 대체하지 않고 해당 파일 처리를 실패시킵니다.
- event overview/저고도 정합 실패: 임의 image-size fallback으로 위치를 만들지 않고 해당 사진을 실패 처리합니다.
- 모델 없음/로드 실패: 실전 파이프라인은 즉시 오류로 종료합니다. `configs/model_paths.yaml`과 weight 배치를 확인합니다.
- Gemini key/SDK 없음: 실전 preflight가 시작 전 실패합니다. 실행 중 API 오류·timeout은 이미지 처리를 막지 않고 검증된 템플릿 보고서를 유지합니다.
- 서버 전송 실패: `data/failed/`와 `runs/<timestamp>/logs/pipeline.log`를 확인합니다.
