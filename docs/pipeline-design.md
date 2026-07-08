# BDA Pipeline Design Tracking

이 문서는 현재 코드 구조, 파이프라인 방식, 좌표계/영상 처리 결정사항을 계속 추적하기 위한 설계 노트입니다. README는 실행 방법 중심으로 유지하고, 세부 설계 판단과 현장 튜닝 포인트는 이 파일에 누적합니다.

## 2026-07-08 현재 핵심 결정

### 1. 전체 맵 BEV 생성의 의미

`전체 맵을 BEV로 편다`는 말은 단순히 좌표 이름만 정한다는 뜻이 아니라, 실제로 overview 이미지를 Homography로 변환해서 위에서 내려다본 기준 이미지 파일을 만든다는 뜻입니다.

현재 기준:

```text
configs/field_map.yaml
field.width_cm = 500
field.height_cm = 400

configs/mission.yaml
event_pipeline.map_scale_px_per_cm = 10

따라서 BEV map image size = 5000 x 4000 px
```

좌표계는 두 개를 분리해서 씁니다.

```text
world coordinate:
  - 단위: cm
  - 범위: x=0~500, y=0~400
  - RW/TW/FA polygon 판정에 사용

BEV image coordinate:
  - 단위: pixel
  - 범위: x=0~5000, y=0~4000
  - SIFT candidate crop, debug image, map matching에 사용
  - world cm 좌표에 scale 10을 곱한 좌표계
```

overview 처리 흐름:

```text
overview image pixel
-> ArUco 4개 검출
-> H_overview_to_world_cm 계산
-> world_to_bev scale matrix 적용
-> H_overview_to_bev_px 계산
-> cv2.warpPerspective()
-> 5000 x 4000 BEV map 이미지 생성
```

즉, 현재 구현은 둘 다 합니다.

- 실제 BEV map 이미지를 생성합니다.
- 동시에 그 BEV map과 같은 기준을 쓰는 world/map 좌표계를 정의합니다.

BEV map은 이후 low-alt 사진과 SIFT/MAGSAC 정합할 기준 이미지입니다. 대회장 ArUco 위치나 경기장 크기가 바뀌면 `configs/field_map.yaml`과 `configs/mission.yaml`의 scale 값을 조정합니다.

### 2. Low-Alt 이미지는 YOLO 전에 BEV warp하지 않는다

저고도 UXO 탐지에서는 이미지를 `warpPerspective`로 펴서 YOLO에 넣지 않습니다.

이유:

- UXO는 작고, BEV warp는 보간을 일으킵니다.
- 작은 물체가 흐려지거나 찌그러질 수 있습니다.
- YOLO 학습/추론 시점이 달라지면 성능이 흔들릴 수 있습니다.

low-alt 처리 흐름:

```text
low-alt image
-> optional undistort
-> CPU: SIFT + USAC_MAGSAC으로 H_low_to_map 계산
-> GPU: 원본 또는 undistort low-alt image에서 UXO YOLO/SAHI 실행
-> UXO bbox center만 H_low_to_map으로 world/map 좌표 변환
-> RW/TW polygon 내부면 accept
-> FA/building/map 밖이면 reject
```

여기서 Homography는 이미지를 YOLO용으로 펴기 위한 것이 아니라, YOLO가 찾은 bbox 중심점의 위치를 전체 map 좌표로 보내기 위한 좌표 변환 도구입니다.

### 3. Undistort 사용 원칙

렌즈 왜곡 보정은 BEV warp와 다릅니다.

```text
undistort:
  - 카메라 렌즈 왜곡 보정
  - 카메라 캘리브레이션 K, D 필요
  - 원본 이미지를 약간 보정한 같은 시점 이미지

BEV warp:
  - 평면 Homography 기반 원근 변환
  - 이미지를 위에서 본 지도처럼 변환
```

드론과 카메라 설정이 고정이면 undistort 캘리브레이션은 보통 한 번 해두고 같은 값을 계속 쓸 수 있습니다. 단, 아래가 바뀌면 다시 확인해야 합니다.

- 카메라 기종 또는 렌즈
- 촬영 해상도
- 영상/사진 모드
- 디지털 줌 또는 왜곡 보정 옵션
- 초점/화각 설정이 의미 있게 바뀌는 경우

YOLO에 undistort 이미지를 넣는 것이 좋은지는 데이터 기준으로 결정합니다.

권장 기본 전략:

```text
1. 대회 전 같은 드론으로 calibration image를 촬영한다.
2. K, D를 추정한다.
3. UXO 학습 데이터도 같은 방식으로 raw와 undistort 버전을 비교한다.
4. undistort가 SIFT 정합과 YOLO 검출 둘 다 개선하면 pipeline에서 켠다.
5. YOLO 성능이 떨어지면 low-alt YOLO는 raw, SIFT만 undistort하는 분리 구조를 검토한다.
```

가장 중요한 원칙:

```text
YOLO 학습 이미지와 추론 이미지의 전처리 방식은 맞춰야 한다.
```

학습을 raw 저고도 이미지로 했다면 추론도 raw가 안전합니다. 학습을 undistort 이미지로 했다면 추론도 undistort를 쓰는 편이 일관됩니다.

현재 코드 기본값:

```yaml
event_pipeline:
  preprocessing:
    undistort_enabled: false
```

즉, 지금은 YOLO에 원본 이미지를 넣습니다. 이 자체는 문제 없습니다. 실제 드론 렌즈 왜곡이 심하지 않거나 학습 데이터가 원본 기반이면 오히려 안정적일 수 있습니다. 다만 SIFT 정합과 zone 변환 정확도는 undistort가 개선할 수 있으므로, calibration 후 현장 전 테스트에서 비교해야 합니다.

## 현재 코드 구조

```text
bda_pipeline/
├─ app/
│  └─ run_mission.py
│     - CLI 진입점
│     - 기본 batch mode와 --event-mode 분기
│
├─ pipeline/
│  ├─ event_pipeline.py
│  │  - 새 이미지 단위 event orchestration
│  │  - overview / low-alt routing
│  └─ changed_sender.py
│     - JSON payload hash 비교
│     - 변경된 JSON만 저장 및 전송
│
├─ core/
│  ├─ event_models.py
│  │  - OverviewMap, CandidateCrop, GeoMatchResult, UxoObservation 등
│  └─ mission_state.py
│     - map_state, pending_low_alt, crater/facility/uxo state 관리
│     - UXO cluster merge
│
├─ vision/
│  ├─ overview_map.py
│  │  - ArUco 4개 기반 overview Homography
│  │  - 5000 x 4000 BEV map 생성
│  ├─ candidate_crops.py
│  │  - RW/TW 중심 SIFT 후보 crop 생성
│  ├─ low_alt_registration.py
│  │  - low-alt image와 BEV crop 사이 SIFT + USAC_MAGSAC 정합
│  ├─ map_geometry.py
│  │  - Homography 합성, point/polygon transform, footprint check
│  ├─ aruco_homography.py
│  │  - 기존 ArUco 탐지/일괄 Homography 유틸
│  └─ zone_mapper.py
│     - world cm 좌표를 RW/TW/FA zone으로 변환
│
├─ detectors/
│  ├─ crater_detector.py
│  ├─ facility_detector.py
│  ├─ uxo_detector.py
│  └─ sahi_uxo_detector.py
│     - low-alt UXO sliced inference wrapper
│
├─ analysis/
│  - MissionResult를 대회 JSON 값으로 분석
│
└─ reporting/
   - 8개 JSON 생성, schema validation, Gemini report fallback
```

## Event Mode 실행 흐름

```text
python -m bda_pipeline.app.run_mission \
  --mission-code LKUSDC8O \
  --source local \
  --event-mode \
  --dry-run
```

흐름:

```text
1. 설정 로드
2. RunArchive 생성
3. start.json 생성 및 dry-run/send
4. 이미지 수신
5. image_id 생성
6. 이미지 로드
7. optional undistort
8. ArUco 탐지
9. expected ArUco 4개 있으면 overview
10. 없으면 low-alt
```

overview:

```text
1. H_overview_to_world_cm 계산
2. H_overview_to_bev_px 계산
3. 5000 x 4000 BEV map 저장
4. RW/TW candidate crop 생성
5. crop SIFT descriptor cache 생성
6. crater/facility detector 실행
7. MissionState 갱신
8. 변경 JSON만 저장/전송
9. pending low-alt가 있으면 재처리
```

low-alt:

```text
1. 유효한 overview map이 없으면 pending 저장
2. SIFT/MAGSAC으로 best crop 선택
3. H_low_to_crop_px 계산
4. crop offset을 붙여 H_low_to_bev_px 계산
5. scale inverse를 붙여 H_low_to_world_cm 계산
6. UXO YOLO/SAHI 실행
7. bbox center를 H_low_to_world_cm으로 변환
8. RW/TW polygon 내부만 accept
9. UXO cluster state 갱신
10. 변경 JSON만 저장/전송
```

## 설정 추적 포인트

현장에서 가장 먼저 볼 설정:

```yaml
event_pipeline:
  map_scale_px_per_cm: 10
  overview:
    expected_aruco_ids: [1, 2, 3, 4]
  preprocessing:
    undistort_enabled: false
    camera_matrix: null
    distortion_coeffs: null
  registration:
    min_good_matches: 50
    min_inliers: 35
    min_inlier_ratio: 0.25
    max_reprojection_error_px: 5.0
  sahi_uxo:
    slice_height: 1024
    slice_width: 1024
    conf: 0.20
  state:
    uxo_merge_distance_cm: 30.0
```

경기장 구조가 바뀌면:

```text
configs/field_map.yaml
```

ArUco 위치, RW/TW/FA polygon, 실제 활주로 길이 단위를 여기서 조정합니다.

## 앞으로 계속 추적할 TODO

- 실제 드론 calibration 값 K, D 확보
- raw vs undistort UXO 학습/추론 성능 비교
- overview ArUco center 4점 방식과 marker corner 16점 방식 비교
- 실제 대회장 BEV map에서 candidate crop 위치 튜닝
- SIFT/MAGSAC threshold 현장 이미지 기준으로 조정
- low-alt geo 실패 이미지 재처리/리포트 강화
- UXO cluster merge distance 현장 스케일 기준 재조정
- SAHI tile size, overlap, confidence GPU 속도 기준 튜닝
