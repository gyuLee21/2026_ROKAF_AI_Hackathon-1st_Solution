# BDA Pipeline Design Tracking

이 문서는 현재 코드 구조, 파이프라인 방식, 좌표계/영상 처리 결정사항을 계속 추적하기 위한 설계 노트입니다. README는 실행 방법 중심으로 유지하고, 세부 설계 판단과 현장 튜닝 포인트는 이 파일에 누적합니다.

폴더별 역할, 사전 준비 데이터 경로, calibration/labeling/dataset 경계는 `docs/project-structure.md`를 기준으로 관리합니다.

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
    camera_profile: "configs/camera/dji_neo2.yaml"
```

즉, 지금은 YOLO에 원본 이미지를 넣습니다. 이 자체는 문제 없습니다. 실제 드론 렌즈 왜곡이 심하지 않거나 학습 데이터가 원본 기반이면 오히려 안정적일 수 있습니다. 다만 SIFT 정합과 zone 변환 정확도는 undistort가 개선할 수 있으므로, calibration 후 현장 전 테스트에서 비교해야 합니다.

구현된 경계:

```text
대회 전:
  python -m bda_pipeline.app.calibrate_camera
  -> configs/camera/dji_neo2.yaml 생성

학습 데이터 준비:
  python -m bda_pipeline.app.undistort_images
  -> raw 이미지 폴더를 profile 기반으로 undistort

실전 main pipeline:
  run_mission은 calibration을 계산하지 않음
  저장된 camera profile만 읽어 이미지 수신 직후 undistort 전처리
  profile이 없으면 warning 후 raw 이미지로 계속 진행
```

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

## 2026-07-11 시나리오 업데이트: 중앙 라우터 기반 운영 흐름

이번 업데이트는 실제 대회 운영 시나리오를 기준으로 합니다. 핵심은 `특정 경로에 이미지가 들어오면 중앙 라우터가 어떤 flow를 실행할지 판단하고 실행한다`는 구조입니다.

현재 코드에서 중앙 라우터에 가장 가까운 위치는 아래 파일입니다.

```text
bda_pipeline/pipeline/event_pipeline.py
```

현재 `EventMissionPipeline.process_image()`가 수행하는 일:

```text
1. image_id 생성
2. 이미지 로드
3. optional undistort
4. ArUco marker 탐지
5. ArUco 예상 ID 4개가 보이면 overview flow
6. 아니면 low-alt UXO flow
```

목표 라우팅은 앞으로 아래처럼 확장합니다.

```text
new image
-> image router
   -> ArUco 4개 검출
      -> high-alt overview / top-view flow
   -> ArUco 4개 미검출 + 카메라가 아래를 보는 일반 저고도 사진
      -> low-alt UXO flow
   -> ArUco 4개 미검출 + 카메라가 약 30도 기울어진 건물 외벽 사진
      -> building exterior damage flow
```

주의: 현재 코드는 `ArUco 4개 미검출`을 모두 low-alt UXO flow로 보냅니다. `기울어진 건물 외벽 촬영인지 판단하는 라우팅`은 아직 구현되어 있지 않습니다.

### 첫 이미지 처리 원칙

대회 운영 시나리오상 첫 이미지는 고고도 overview 사진이어야 합니다.

목표:

```text
첫 이미지
-> 반드시 high-alt overview로 기대
-> ArUco marker 4개 검출 확인
-> 성공 시 BEV map 생성 및 map_state 초기화
-> 실패 시 명확한 경고/재촬영 요청 상태로 남김
```

현재 구현:

```text
첫 이미지에서 ArUco 4개가 보이면 overview flow 정상 실행
첫 이미지에서 ArUco 4개가 안 보이면 low-alt flow로 들어감
하지만 유효한 map_state가 없으므로 pending_low_alt에 저장됨
```

즉, 현재도 큰 사고 없이 멈추지는 않지만, `첫 이미지는 overview여야 한다`는 강한 검증 정책은 아직 없습니다. 다음 구현 단계에서 `first_image_requires_overview` 같은 설정과 명시적 상태를 추가하는 것이 맞습니다.

## 목표 시나리오 상세

### 1. High-Alt Overview / Top-View Flow

운영:

```text
1. 드론이 고고도로 상승
2. 전체 경기장을 top-view에 가깝게 촬영
3. ArUco marker 4개 인식
4. Homography 계산
5. overview 이미지를 BEV map으로 변환
6. 사전에 알고 있는 비율과 polygon에 따라 구역 식별
7. 건물 구역 crop
8. 활주로 + 유도로 구역 crop
```

분석:

```text
건물 crop
-> facility/fire YOLO
-> 건물별 화재 여부 분석

활주로 + 유도로 crop
-> crater YOLO
-> 폭파구 탐지

선택 가능
-> overview에서도 UXO를 같이 학습/탐지할 수 있음
-> 단, 작은 UXO는 저고도 SAHI flow가 기본
```

현재 구현 상태:

```text
구현됨:
  - ArUco 4개 기반 overview routing
  - H_overview_to_world_cm 계산
  - 5000 x 4000 BEV map 생성
  - RW/TW candidate crop 생성
  - crop SIFT descriptor cache 생성
  - crater/facility detector 실행
  - MissionState 갱신
  - 변경 JSON만 전송

부분 구현:
  - 건물 crop별 fire 분석은 아직 명시적 crop pipeline이 아님
  - 현재 facility detector는 overview image 기준으로 실행됨
  - crater detector도 RW/TW crop 전용이 아니라 overview image 기준으로 실행됨

미구현:
  - overview crop별 detector dispatch
  - overview에서 UXO도 같이 탐지하는 선택 모드
```

### 2. Low-Alt UXO Flow

운영:

```text
1. overview map 생성 후 드론이 저고도로 하강
2. 활주로/유도로를 적당한 overlap을 두고 여러 장 촬영
3. 각 저고도 사진에서 UXO YOLO + SAHI sliced inference 수행
4. SIFT + USAC_MAGSAC으로 현재 저고도 사진이 전체 BEV map의 어느 위치인지 정합
5. UXO bbox center를 전체 map 좌표로 변환
6. RW/TW polygon hit-test
7. MissionState 갱신
8. 이전 state와 달라졌으면 JSON 재전송
```

현재 구현 상태:

```text
구현됨:
  - low-alt image 입력
  - 유효한 BEV map이 없으면 pending_low_alt 저장
  - BEV candidate crop과 low-alt image 사이 SIFT + USAC_MAGSAC 정합
  - H_low_to_crop_px -> H_low_to_bev_px -> H_low_to_world_cm 합성
  - SAHI-style UXO detector wrapper
  - bbox center를 world/map 좌표로 변환
  - RW/TW polygon 내부만 accept
  - UXO cluster 기반 MissionState 갱신
  - 변경 JSON만 hash 비교 후 전송

부분 구현:
  - overlap된 여러 이미지에서 동일 UXO merge는 같은 zone + 거리 기준으로 구현됨
  - 관측 품질 비교는 inlier_count, confidence, reprojection_error 기준으로 단순 구현됨

미구현 또는 보강 필요:
  - 대회 규정상 `한 구간에 UXO 최대 1개` 제한의 강제 적용
  - 같은 zone에서 두 UXO 후보가 생겼을 때 conflict policy
  - UXO 미검출이 반복될 때 삭제/유지 정책
  - geo 실패 이미지 재처리 정책 고도화
```

### 3. Building Exterior Damage Flow

운영:

```text
1. 사람이 육안으로 외벽 파손 위치 확인
2. 드론이 해당 건물 근처로 이동
3. 짐벌을 약 30도 정도 기울여 외벽과 파손 부위를 촬영
4. YOLO가 건물 ID 후보와 damage를 탐지
5. 건물 ID가 명확하면 해당 건물 damage JSON 생성/전송
6. 일반 건물 후보가 여러 개 검출되면 SIFT + USAC_MAGSAC으로 전체 map/건물 crop과 비교해 건물 식별
7. MissionState 갱신 후 변경 JSON 전송
```

예상 모델 출력:

```text
classes:
  - building_1
  - building_2
  - building_3
  - building_4
  - building_5
  - building_6
  - damage
```

현재 구현 상태:

```text
미구현:
  - building exterior damage detector
  - 카메라 기울기 기반 flow routing
  - building ID 후보와 damage bbox association
  - 일반 건물 후보 다중 검출 시 SIFT 기반 건물 식별
  - exterior damage 결과를 대회 JSON에 어떻게 매핑할지 정책
```

설계상 위치:

```text
bda_pipeline/pipeline/event_pipeline.py
  - routing 분기 추가

bda_pipeline/detectors/
  - building_exterior_detector.py 추가 후보

bda_pipeline/vision/
  - building_matcher.py 또는 exterior_registration.py 추가 후보

bda_pipeline/core/mission_state.py
  - facility exterior damage state 확장
```

## State 관리 정책

서버 전송 JSON은 탐지 결과를 바로 쓰지 않고 MissionState를 거쳐야 합니다.

현재 구현:

```text
MissionState
  - craters
  - facilities
  - uxo_clusters
  - runway_available_length_m
  - map_state
  - candidate_crops
  - pending_low_alt

ChangedJsonSender
  - MissionState -> MissionResult -> JSON payload
  - payload hash 비교
  - 마지막 전송 성공 payload와 다르면 저장/전송
  - 같으면 전송 생략
  - 전송 실패 payload는 pending으로 유지하고 다음 이미지 전/종료 시 재시도
```

목표 보강:

```text
UXO:
  - 대회 규정: 한 구간에 최대 1개
  - state에서도 zone별 UXO 최대 1개를 강제해야 함
  - 같은 zone에서 새 후보가 들어오면 confidence, geo quality, observation count 기준으로 대표값 선택

Crater:
  - 같은 zone/근접 위치 중복 제거
  - 활주로 가용 길이 재계산

Facility:
  - normal / fire / destroy / exterior_damage 등 상태 충돌 정책 필요
  - 우선순위 정책을 class_map 또는 별도 config로 관리
```

## 현재 아이디어 대비 구현 커버리지

| 항목 | 현재 상태 | 비고 |
| --- | --- | --- |
| 중앙 라우터 | 부분 구현 | `EventMissionPipeline.process_image()`가 ArUco 기준 라우팅 |
| local inbox 지속 감시 | 구현 | 안정화 검사 후 별도 watcher thread에서 FIFO queue 적재 |
| 다중 이미지 동시 유입 | 구현 | 모든 완성 이미지를 queue에 넣고 라우터는 순차 처리 |
| 첫 이미지 overview 강제 | 미구현 | 현재는 marker 없으면 low-alt pending |
| ArUco 4개 overview 판별 | 구현 | `OverviewMapBuilder.is_overview()` |
| Homography 기반 BEV map | 구현 | 500x400cm, scale 10 -> 5000x4000px |
| 건물 crop 생성 | 미구현 | 현재 crop은 RW/TW 후보 중심 |
| RW/TW crop 생성 | 구현 | `CandidateCropBuilder` |
| 건물 화재 YOLO | 부분 구현 | detector는 있으나 건물 crop별 실행 아님 |
| 폭파구 YOLO | 부분 구현 | detector는 있으나 RW/TW crop 전용 실행 아님 |
| overview UXO 선택 탐지 | 미구현 | 추후 optional detector dispatch |
| low-alt UXO YOLO + SAHI | 구현 | `SahiUXODetector` |
| low-alt SIFT + USAC_MAGSAC | 구현 | `LowAltRegistrar` |
| bbox center map 좌표 변환 | 구현 | `H_low_to_world_cm` 사용 |
| RW/TW 내부 UXO만 반영 | 구현 | zone prefix filter |
| overlap 이미지 UXO merge | 부분 구현 | 같은 zone + 거리 기준 |
| 한 구간 UXO 최대 1개 | 미구현 | state policy 보강 필요 |
| 변경 시 JSON 재전송 | 구현 | 성공 hash 비교, 실패 payload pending 재시도 |
| 건물 외벽 파손 flow | 미구현 | 별도 router branch/model/state 필요 |
| tilted camera 판별 | 미구현 | metadata/EXIF/gimbal angle 또는 heuristic 필요 |

## 다음 구현 우선순위

1. `ImageRouter` 모듈 분리
   - 현재 `EventMissionPipeline.process_image()` 안에 있는 routing을 별도 모듈로 분리
   - first image overview requirement 설정 추가
   - route enum: `OVERVIEW`, `LOW_ALT_UXO`, `BUILDING_EXTERIOR`, `PENDING`, `REJECTED`

2. State 규칙 강화
   - UXO zone별 최대 1개 정책
   - conflict resolution policy 추가
   - state snapshot/debug JSON 강화

3. Overview crop별 detector dispatch
   - building crop -> fire/facility detector
   - runway/taxiway crop -> crater detector
   - optional UXO overview detector hook

4. Building exterior damage flow 추가
   - detector 추가
   - gimbal angle 또는 촬영 metadata 기반 routing
   - SIFT 기반 건물 식별 fallback
   - facility/exterior damage JSON 매핑 정책 확정
