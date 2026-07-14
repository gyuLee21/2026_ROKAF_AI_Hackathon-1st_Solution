# Project Structure

이 문서는 코드, 설정, 데이터, 학습, 카메라 캘리브레이션 경로의 역할을 정리합니다. 원칙은 `main mission flow`, `사전 준비`, `학습 데이터 준비`, `실행 산출물`을 섞지 않는 것입니다.

## 전체 구조

```text
teamaf/
├─ run_mission.bat          # mission.yaml 기반 Windows 원클릭 실행
├─ bda_pipeline/
│  ├─ app/
│  ├─ pipeline/
│  ├─ core/
│  ├─ io/
│  ├─ vision/
│  ├─ detectors/
│  ├─ analysis/
│  ├─ reporting/
│  ├─ diagnostics/
│  ├─ training/
│  └─ calibration/
│
├─ configs/
│  ├─ mission.yaml
│  ├─ field_map.yaml
│  ├─ class_map.yaml
│  ├─ model_paths.yaml
│  ├─ training.yaml
│  ├─ schemas/
│  └─ camera/
│
├─ data/
│  ├─ calibration/
│  ├─ raw/
│  ├─ processed/
│  ├─ labeling/
│  ├─ datasets/
│  ├─ local_inbox/
│  ├─ ai_outbox/
│  ├─ sent/
│  ├─ failed/
│  └─ archive/
│
├─ models/
├─ field_workbench/        # 서버와 무관한 현장 단계별 학습/영상/좌표 점검 CLI
├─ docs/
├─ runs/
├─ scripts/
└─ tests/
```

`run_mission.bat`은 별도 설정을 가지지 않고 `configs/mission.yaml`만 읽습니다. 실제 실행 옵션의 단일 기준은 `execution` 섹션이며, Python CLI는 긴급 override와 테스트에만 사용합니다.

## 코드 경로

### `bda_pipeline/app/`

CLI 진입점입니다. 사용자가 직접 실행하는 명령은 이 경로에 둡니다.

현재:

```text
run_mission.py
dry_run.py
train_models.py
calibrate_homography.py
calibrate_camera.py
undistort_images.py
prepare.py
prepare_facility_crops.py
prepare_overview_fire_crops.py
benchmark_model.py
validate_overview_fire.py
```

역할:

- `run_mission.py`: 실제 대회 mission pipeline 실행
- `prepare.py`: 대회 전 사전 준비 통합 진입점
- `calibrate_camera.py`: checkerboard 이미지로 camera profile 생성
- `undistort_images.py`: 학습 데이터 생성용 폴더 단위 undistort 도구
- `prepare_facility_crops.py`: 학습된 building detector로 실전과 같은 최대 bbox+margin+square-padding crop을 만들고 수동 분류 라벨링용 manifest 저장
- `prepare_overview_fire_crops.py`: raw overview 또는 BEV manifest를 같은 6개 FA ROI로 crop하고 group 단위 split과 classification manifest 저장
- `benchmark_model.py`: task별 실전 전처리·추론 시간/VRAM 진단
- `validate_overview_fire.py`: 현장 overview 사진의 FA 구역 단위 화재 recall 검증

주의:

```text
run_mission.py는 camera calibration 자체를 계산하지 않는다.
run_mission.py는 저장된 camera profile을 읽어서 이미지 수신 직후 undistort 전처리만 수행한다.
```

### `bda_pipeline/calibration/`

드론 카메라 렌즈 왜곡 보정값을 구하고 적용하는 사전 준비 로직을 둘 경로입니다.

구현 파일:

```text
camera_calibrator.py
camera_profile.py
undistort.py
```

역할:

- 체커보드 또는 ChArUco 이미지에서 camera matrix `K` 계산
- distortion coefficients `D` 계산
- `configs/camera/dji_neo2.yaml` 저장/로드
- 저장된 profile로 이미지 undistort

현재 기본 구현은 9x6 inner-corner checkerboard와 최소 15장의 유효 이미지를 사용합니다. ChArUco는 추후 필요 시 확장합니다.

이 경로는 mission 판단 로직, YOLO detector, JSON 생성 로직과 분리합니다.

### `bda_pipeline/training/`

YOLO 학습 로직입니다. main pipeline에서 import하거나 호출하지 않는 독립 사전 준비 도구입니다.

역할:

- detection task는 `data.yaml`, classification task는 ImageFolder dataset root를 읽어 모델 학습
- 학습 완료 `best.pt`를 `models/*/best.pt`로 복사

### `bda_pipeline/pipeline/`

실제 mission orchestration입니다.

역할:

- 이미지 단위 event pipeline
- `image_router.py`의 overview / geolocate / facility-closeup routing
- 전체 BEV SIFT cache와 저고도 단일 FLANN/MAGSAC 정합
- SIFT 위치 판정 후 low-alt hazards 또는 시설 파손 detector 선택
- state 변경 시 JSON 전송

### `bda_pipeline/detectors/sahi_inference.py`

저고도 UXO/폭파구 통합 resident YOLO/SAHI 실행 계층입니다.

- 한 원본 이미지를 overlap tile로 분할
- 지원되는 SAHI 버전에서는 tile batch 추론
- 시설 building detector와 condition classifier는 별도 resident wrapper를 사용
- 네 모델을 mission 시작 전에 warm-up하고 이후 이미지에서 재사용
- task별 class mapping은 wrapper detector에서 주입; dummy factory는 전용 dry-run에서만 활성화

### `bda_pipeline/reporting/async_report.py`

Gemini 문장 생성을 이미지 처리와 분리합니다. active 요청 하나와 가장 최신 pending snapshot 하나만 유지하며, 완료 결과는 main thread가 version을 확인한 뒤 `MissionState`에 반영합니다.

### `bda_pipeline/diagnostics/`

mission state를 변경하거나 서버에 전송하지 않는 현장 검증 도구입니다. 모델 benchmark와 overview 화재 recall 검증이 실제 model factory, ROI cropper와 전처리 설정을 재사용합니다.

## 설정 경로

### `configs/camera/`

카메라 캘리브레이션 결과 profile을 저장합니다.

예정 파일:

```text
configs/camera/dji_neo2.yaml
```

예상 내용:

```yaml
camera:
  name: "dji_neo2"
  image_width: 3840
  image_height: 2160
  camera_matrix:
    - [fx, 0, cx]
    - [0, fy, cy]
    - [0, 0, 1]
  distortion_coeffs: [k1, k2, p1, p2, k3]
  reprojection_error: 0.0
  calibrated_at: "YYYY-MM-DD"
```

이 파일은 `prepare` 단계에서 생성하고, `run_mission`과 학습 데이터 전처리에서 읽습니다.

### `configs/mission.yaml`

실제 mission 실행 설정입니다.

역할:

- mission code
- 서버 endpoint
- ADB/local source
- event pipeline routing 설정
- undistort 사용 여부
- SIFT/MAGSAC threshold
- UXO SAHI, 시설 full-frame/SAHI 선택
- 모델별 class confidence threshold
- Gemini background timeout과 image monitor deadline policy

### `configs/training.yaml`

학습 전용 설정입니다. mission runtime과 분리합니다.

## 데이터 경로

### `data/calibration/dji_neo2/`

DJI Neo2 카메라 캘리브레이션 전용 데이터입니다.

```text
data/calibration/dji_neo2/
├─ raw/
├─ debug/
├─ undistorted/
└─ reports/
```

역할:

- `raw/`: 체커보드 또는 ChArUco 원본 이미지
- `debug/`: corner 검출 결과 시각화
- `undistorted/`: 보정 결과 확인 이미지
- `reports/`: calibration 결과 백업 JSON/YAML

이 데이터는 mission 실행 입력 이미지와 섞지 않습니다.

### `data/raw/drone_images/`

드론으로 수집한 원본 이미지 보관 위치입니다.

```text
data/raw/drone_images/
├─ overview/
├─ low_alt_hazards/
└─ building_exterior/
```

역할:

- `overview/`: 고고도 top-view 이미지
- `low_alt_hazards/`: 저고도 불발탄과 폭파구 통합 탐지 이미지
- `building_exterior/`: 기울어진 짐벌로 촬영한 건물 외벽 파손 이미지

원본은 항상 보존합니다. undistort 결과나 학습 데이터셋과 섞지 않습니다.

### `data/processed/undistorted/dji_neo2/`

저장된 `configs/camera/dji_neo2.yaml` profile로 undistort한 이미지 산출물입니다.

역할:

- 학습 데이터 생성 전 중간 산출물
- raw vs undistort 비교 실험
- 라벨링 전처리 결과 보관

주의:

```text
추론에서 undistort를 사용할 계획이면,
학습 데이터도 같은 camera profile로 undistort한 이미지를 기준으로 만드는 것이 안전하다.
```

### `data/labeling/`

라벨링 작업 공간입니다.

```text
data/labeling/
├─ dataset1_overview/
├─ dataset2_low_alt_hazards/
└─ dataset3_damage_only/
   ├─ facility_building/       # building bbox 라벨링 작업물
   ├─ facility_condition_raw/  # detector crop 생성 전 근접 원본
   └─ facility_condition_crops/
      ├─ unlabeled/            # 실전 전처리로 생성한 수동 분류 대기 crop
      └─ crop_manifest.json
```

역할:

- 라벨링 툴 export 전후 작업물
- 사람이 검수 중인 중간 데이터
- 최종 YOLO dataset으로 확정되기 전 단계

라벨 검수와 원본 배경 촬영 단위 train/val 분할이 끝나면 `overview_fire`, `low_alt_hazards`, `facility_building`, `facility_condition`으로 변환합니다. 고고도는 원본/BEV에서 FA ROI 6개를 crop해 `fire/non_fire`로 분류하고, 저고도에는 UXO 3종과 폭파구 3종을 bbox 라벨링합니다. 시설은 원본의 모든 건물을 `building` bbox로 라벨링해 detector를 학습한 뒤, 별도 근접 원본 crop을 사람이 `normal/damage`로 분류합니다.

### `data/datasets/`

YOLO 학습에 바로 넣는 최종 데이터셋입니다.

```text
data/datasets/
├─ overview_fire/
├─ low_alt_hazards/
├─ facility_building/
└─ facility_condition/
```

`low_alt_hazards`와 `facility_building` detection task는 일반적인 Ultralytics 구조를 따릅니다.

```text
task_dataset/
├─ data.yaml
├─ images/
│  ├─ train/
│  └─ val/
└─ labels/
   ├─ train/
   └─ val/
```

`overview_fire`와 `facility_condition`은 classification 폴더 구조를 사용합니다.

```text
overview_fire/
├─ train/
│  ├─ fire/
│  └─ non_fire/
├─ val/
│  ├─ fire/
│  └─ non_fire/
└─ crop_manifest.json
```

근접 시설 상태 dataset은 다음 구조를 사용합니다.

```text
facility_condition/
├─ train/
│  ├─ damage/
│  └─ normal/
└─ val/
   ├─ damage/
   └─ normal/
```

이 폴더는 `prepare_facility_crops.py --mode unlabeled`가 undistort, 최대 면적 building bbox, 10% margin 또는 중앙 60% fallback, 종횡비 보존 정사각형 padding을 적용해 만든 crop을 사람이 분류한 결과입니다. 가변 bbox를 직접 늘이지 않으며 padding 값은 `configs/model_paths.yaml`에서 조절합니다.

## 모델 경로

```text
models/
├─ overview_fire/
├─ low_alt_hazards/
├─ facility_building/
└─ facility_condition/
```

역할:

- `models/overview_fire/best.pt`: 고고도 BEV의 FA ROI crop을 `fire/non_fire`로 분류하는 YOLO26n-cls 모델
- `models/low_alt_hazards/best.pt`: 저고도 UXO 3종과 폭파구 3종 통합 SAHI 모델
- `models/facility_building/best.pt`: 단일 클래스 building detection 모델
- `models/facility_condition/best.pt`: normal/damage YOLO classification 모델

## 권장 작업 흐름

### 1. 드론 수령 후 카메라 준비

```text
data/calibration/dji_neo2/raw/
-> python -m bda_pipeline.app.calibrate_camera
-> configs/camera/dji_neo2.yaml 생성
```

### 2. 학습 데이터 준비

```text
data/raw/drone_images/*
-> python -m bda_pipeline.app.undistort_images
-> data/processed/undistorted/dji_neo2/
-> data/labeling/*
-> facility_building bbox 라벨링/학습
-> python -m bda_pipeline.app.prepare_facility_crops --mode unlabeled
-> 생성 crop의 damage/normal 수동 분류
-> data/datasets/*
```

### 3. 모델 학습

```text
data/datasets/*
-> bda_pipeline.app.train_models
-> models/*/best.pt
```

### 4. 실전 실행

```text
image source
-> raw archive
-> configs/camera/dji_neo2.yaml로 undistort 전처리
-> run_mission event pipeline
-> JSON 생성/전송
```

## 경계 규칙

- `run_mission`은 camera calibration을 계산하지 않는다.
- `run_mission`은 저장된 camera profile로 undistort 전처리만 한다.
- calibration 이미지는 `data/calibration/`에만 둔다.
- 원본 드론 이미지는 `data/raw/drone_images/`에 보관한다.
- undistort 중간 산출물은 `data/processed/`에 둔다.
- 라벨링 중간 작업물은 `data/labeling/`에 둔다.
- 학습 가능한 최종 데이터셋만 `data/datasets/`에 둔다.
- 학습 완료 모델만 `models/`에 둔다.
