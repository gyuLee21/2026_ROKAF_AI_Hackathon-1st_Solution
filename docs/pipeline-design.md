# BDA Pipeline Design Tracking

## Current overview-fire registration policy (2026-07-14)

This section supersedes older routing diagrams below when they conflict.

1. The permanent reference is
   `data/reference/overview/DJI_20260714155146_0073_D.JPG` and requires all four
   expected ArUco markers.
2. Mission startup uses it to create the 5000x4000 BEV and global SIFT feature
   cache before processing current observations.
3. A later image with all four markers uses ArUco homography directly.
4. A later image with at least two expected markers is treated as an overview
   and recovered against the authoritative BEV by SIFT/MAGSAC.
5. A later image with fewer than two expected markers is not eligible for
   overview fire classification and follows the normal close-up/geolocation
   routing rules.
6. Both paths use the same six `FacilityRoiCropper` crops and the resident fire
   and damage classifiers. Final status follows `fire > destroy > normal`;
   threshold failures do not update a later observation.
7. The permanent image supplies geometry only. Its old fire classification is
   never applied to `MissionState`; the first current overview initializes
   facility status.

The shared implementation is `bda_pipeline/vision/overview_recovery.py`, with
thresholds under `event_pipeline.overview` in `configs/mission.yaml`.

이 문서는 현재 코드 구조, 파이프라인 방식, 좌표계/영상 처리 결정사항을 계속 추적하기 위한 설계 노트입니다. README는 실행 방법 중심으로 유지하고, 세부 설계 판단과 현장 튜닝 포인트는 이 파일에 누적합니다.

폴더별 역할, 사전 준비 데이터 경로, calibration/labeling/dataset 경계는 `docs/project-structure.md`를 기준으로 관리합니다.

## 2026-07-13 현행 전체 구조 설계

이 절이 실제 대회 event mode의 권위 있는 기준입니다. 아래쪽 날짜별 섹션은 설계가 바뀐 과정을 보존한 기록이며, 내용이 충돌하면 이 절을 우선합니다. 특히 과거의 `SIFT 정합 실패 -> facility_closeup` 방식은 폐기되었습니다.

### 1. 설계 목표와 경계

프로그램은 준비 시간에 한 번 실행한 뒤 사람이 노트북을 다시 조작하지 않아도 다음 과정을 계속 수행해야 합니다.

```text
이미지 수신
-> 안정화 확인 및 FIFO queue 저장
-> 중앙 ImageRouter
-> 필요한 flow 하나 선택
-> 분석 결과를 MissionState에 병합
-> 대회 JSON으로 mapping
-> 이전에 성공적으로 보낸 payload와 달라진 JSON만 전송
-> 로그, 입력, 좌표 정합, 탐지 결과, JSON 백업
```

모듈 경계는 다음과 같습니다.

- `io/`: 이미지 수신, 폴더 감시, queue, HTTP 전송
- `pipeline/image_router.py`: 현재 이미지가 들어갈 1차 flow만 결정
- `pipeline/event_pipeline.py`: flow 간 실행 순서와 state transition 조정
- `vision/`: ArUco, Homography, BEV, SIFT/MAGSAC, 좌표 변환, polygon 판정
- `detectors/`: 고고도 통합 모델, UXO, 건물 검출, 시설 상태 분류와 crop 정책
- `core/mission_state.py`: 지금까지 확정된 임무 결과와 다음 촬영 예약 상태 관리
- `reporting/`: state를 8개 대회 JSON 형식으로 변환하고 schema 검증
- `pipeline/changed_sender.py`: payload hash 비교, 변경 전송, 실패 재시도

라우터는 모델 내부 구현을 알지 않습니다. detector도 JSON 전송을 알지 않습니다. 좌표 변환 코드도 YOLO를 직접 호출하지 않습니다. 이 경계를 유지해야 대회장에서 모델, threshold, 촬영 순서 또는 서버 주소가 바뀌어도 해당 모듈만 교체할 수 있습니다.

### 2. 프로그램 시작과 첫 이미지 규칙

준비 시간에 프로그램을 시작하면 strict preflight와 모델 weight 6개 선로딩을 끝내고, 기존 inbox/ADB 사진을 이전 회차 기준으로 먼저 표시합니다. 그 다음 `start.json`을 생성·검증·동기 전송한 뒤 새 이미지 처리를 시작합니다.

대회 촬영 절차상 **첫 번째 입력 이미지는 반드시 고고도 overview 사진**이어야 합니다.

```text
first image
-> 원본 이미지 전처리
-> 예상 ArUco ID 4개 검출
-> 성공: overview flow 및 기준 map 초기화
-> 실패: 첫 overview 실패로 기록하고 재촬영 필요
```

첫 overview는 확정된 운영 규칙이므로 flag가 아닙니다. 유효한 기준 map이 없는 상태에서 ArUco 4개가 보이지 않는 이미지는 항상 처리하지 않고 명시적으로 실패시킵니다. 파일 감시는 계속되며, 다음 유효 overview 사진으로 다시 시도할 수 있습니다.

### 3. 중앙 ImageRouter

특정 경로에 사진이 들어오면 `DirectoryImageWatcher`가 파일 크기와 수정 시간이 안정됐는지 확인합니다. 완성된 이미지만 `ImageQueue`에 넣고, `EventMissionPipeline.process_image()`가 한 장씩 `ImageRouter`로 전달합니다.

1차 라우팅 입력은 두 가지뿐입니다.

- 현재 이미지에서 예상 ArUco marker 4개가 모두 검출됐는가
- `MissionState.pending_facility_closeup`에 직전 시설 위치 확인샷이 예약한 target이 있는가

```text
ArUco 4개 검출
-> OVERVIEW

ArUco 4개 미검출 + facility target 있음
-> FACILITY_CLOSEUP

ArUco 4개 미검출 + facility target 없음
-> GEOLOCATE
```

`GEOLOCATE`에서는 SIFT + USAC_MAGSAC 결과로 2차 라우팅합니다.

```text
정합 성공 + 이미지 중심이 FA polygon
-> FACILITY_POSITION_CONFIRMATION

정합 성공 + 이미지 중심이 RW/TW polygon
-> LOW_ALT_UXO

정합 실패 또는 어느 polygon에도 속하지 않음
-> detector 실행 없이 실패/무시 로그
```

정합 실패를 시설 근접샷으로 해석하지 않습니다. 실제 UXO 사진도 blur, 조명, overlap 부족으로 정합에 실패할 수 있기 때문입니다.

### 4. 고고도 Overview Flow

촬영 시나리오:

```text
드론 고고도 상승
-> 경기장 전체 top-view 촬영
-> ArUco marker 4개 검출
-> H_overview_to_world_cm 계산
-> H_overview_to_bev_px 계산
-> warpPerspective로 5000 x 4000 BEV map 생성
```

BEV map은 실제로 평면화하고 resampling한 NumPy/OpenCV 이미지이며, 단순히 좌표 이름만 정하는 것이 아닙니다. DJI Neo 2 원본 최대 사진은 4000x3000이고, world 좌표 `500cm x 400cm`에 기본 scale 10을 적용해 width 5000px x height 4000px 출력 배열을 만듭니다. 보간으로 원본에 없던 디테일이 생기지는 않습니다.

처음 성공한 overview 한 장만 저고도 정합의 **기준 map**으로 등록합니다. 이때 전체 BEV의 SIFT descriptor와 FLANN index를 한 번 생성하며, 이후 overview가 다시 들어와도 기준 map과 정합 cache는 교체하지 않습니다. 최초 overview에서는 이 CPU 작업을 GPU 6-crop classification과 동시에 시작하고, SIFT와 여섯 분류가 모두 성공한 뒤에만 기준 map과 시설 결과를 반영합니다.

```text
첫 유효 overview
-> 5000x4000 기준 BEV 생성
-> CPU: 전체 BEV SIFT descriptor/FLANN index 1회 생성
   + GPU: FA-01~FA-06 crop의 fire/damage 분류 실행
-> SIFT와 6개 crop 분류가 모두 성공하면 기준 map 확정
-> RW/TW 합집합 경계 5000x2400 crop 생성
-> overview_hazards를 1024 tile, overlap 20% SAHI로 실행
-> 전체 BEV/world 좌표 복원 후 시설·UXO·폭파구·활주로 상태 확정

후속 overview
-> 현재 이미지의 ArUco Homography만 계산
-> 고정 좌표계와 같은 5000x4000 임시 BEV 생성
-> overview_fire/overview_damage 6-crop classification 실행
-> RW/TW 5000x2400 crop의 overview_hazards SAHI 실행
-> 기준 BEV, map version, SIFT/FLANN cache는 유지
```

고고도 학습 모델 `overview_fire`는 건물 종류와 zone을 학습하지 않고 두 상태만 분류합니다.

```text
class 0: fire1
class 1: fire2
class 2: nonfire
```

- crop은 생성 시점부터 `FA-01~FA-06` zone metadata를 가지며 모델 결과와 zone을 bbox 위치로 다시 추정하지 않습니다.
- `fire1`과 `fire2`는 해당 zone의 상태를 `fire`, `nonfire`는 `normal` 관측으로 변환합니다. confidence 0.60 미만은 uncertain이며 첫 overview에서는 전체 촬영을 거부하고, 후속 overview에서는 해당 zone을 갱신하지 않습니다.
- 건물 외벽 `destroy`는 이 모델이 아니라 별도의 2장 촬영 `facility_closeup` flow에서 판정합니다.

고고도 시설 분류는 SAHI를 사용하지 않으며 5000x4000 BEV에서 시설 ROI 여섯 장을 추출해 `imgsz=512`, batch 6으로 처리합니다. 그 다음 별도 `overview_hazards` 모델은 BEV의 RW/TW 구역이 연속해서 차지하는 `x=0..5000`, `y=800..3200` 영역만 crop해 `1024x1024`, overlap 20% SAHI를 실행합니다. 검출 bbox는 crop offset을 더해 전체 BEV 좌표로 복원하고 `1 / scale_px_per_cm` 행렬로 world cm에 매핑합니다. 마지막으로 RW/TW polygon 밖의 결과를 버린 뒤 기존 저고도 결과와 같은 MissionState, 중복 관리, 활주로 상태, JSON 및 보고서에 병합합니다.

고고도와 저고도 hazard 모델은 클래스 순서만 공유하고 weight와 detector 인스턴스는 분리합니다. 저고도 흐름은 기존대로 원본 사진에서 SIFT 정합 후 `low_alt_hazards` SAHI를 수행하며, 고고도 모델 추가로 실행 순서나 좌표 처리 방식이 바뀌지 않습니다.

classification threshold는 `configs/model_paths.yaml`의 `fire1`, `fire2`, `nonfire` 값으로 각각 적용합니다. Top-1 label의 confidence가 해당 threshold보다 낮으면 정상으로 강제하지 않고 uncertain으로 남깁니다.

### 5. 저고도 위치 정합과 UXO/폭파구 통합 Flow

저고도 사진은 YOLO 입력용으로 BEV 평면화하지 않습니다. 작은 UXO와 폭파구 경계가 `warpPerspective` 보간으로 흐려질 수 있기 때문입니다. 위치 확인과 world geometry 진단에는 Homography를 사용합니다.

```text
원본 low-alt image
-> SIFT feature 추출
-> 전체 BEV map의 캐시된 descriptor/FLANN index와 matching 1회
-> Lowe ratio test
-> USAC_MAGSAC Homography와 inlier 계산
-> H_low_to_bev 직접 계산
-> BEV scale inverse를 합성해 H_low_to_world 계산
```

5000x4000 map의 SIFT 특징 추출과 FLANN train은 overview map이 갱신될 때 한 번만 수행합니다. 저고도 사진마다 map을 다시 분석하지 않으며, 저고도 SIFT 1회, 캐시된 map index와 FLANN 1회, MAGSAC 1회만 실행합니다. map keypoint가 처음부터 전역 BEV 좌표이므로 crop offset은 필요하지 않습니다.

#### SIFT, FLANN, MAGSAC 역할

세 알고리즘은 대체 관계가 아니라 연속된 세 단계입니다.

```text
SIFT
-> 이미지에서 코너/무늬 같은 keypoint 탐지
-> 회전과 크기 변화에 비교적 강한 128차원 descriptor 생성

FLANN + Lowe ratio test
-> 저고도 descriptor와 전체 BEV descriptor 중 가까운 후보를 빠르게 검색
-> 1등과 2등 후보가 너무 비슷한 애매한 match 제거

USAC_MAGSAC
-> 남은 match 중 하나의 평면 Homography로 설명되는 inlier만 선택
-> 오매칭을 버리고 H_low_to_bev 계산
```

SIFT만으로는 두 이미지의 점이 어느 점과 대응하는지 알 수 없고, FLANN만으로는 우연히 비슷한 무늬를 제거할 수 없으며, MAGSAC은 descriptor가 없으면 대응 후보 자체를 만들 수 없습니다. 따라서 세 단계가 모두 필요합니다.

#### LoFTR fallback 판단

LoFTR는 keypoint detector 없이 두 이미지의 dense correspondence를 coarse-to-fine Transformer로 계산합니다. 낮은 texture나 반복 무늬에서 SIFT보다 많은 대응점을 만들 가능성이 있어 fallback 후보로 적합합니다.

다만 LoFTR 특징은 두 이미지의 cross-attention으로 함께 계산되므로 전체 BEV descriptor를 SIFT처럼 완전히 미리 캐시해 두고 저고도 사진마다 가볍게 검색할 수 없습니다. 5000x4000 BEV와 저고도 원본을 그대로 넣는 것도 GPU 메모리와 시간 부담이 큽니다.

따라서 기본 설계는 다음과 같습니다.

```text
1차: 전체-map SIFT + FLANN + MAGSAC
-> 품질 통과: 즉시 사용
-> 품질 실패: geo_failed

선택적 2차 fallback(실제 사진 benchmark 후):
-> BEV/저고도 이미지를 LoFTR 입력 크기로 축소 또는 제한된 검색 영역 사용
-> outdoor weight로 pair matching
-> 동일한 MAGSAC/품질 검사를 다시 통과한 경우에만 사용
```

현재 기본 코드에는 LoFTR를 넣지 않습니다. 별도 weight와 `kornia`, 추가 GPU 메모리/지연이 필요하고, 아직 실제 경기장 사진에서 SIFT 경로가 부족하다는 benchmark 근거가 없기 때문입니다. 현재 검증 환경은 CUDA PyTorch를 사용하며, LoFTR는 실제 SIFT 실패율을 측정한 뒤에만 선택적 fallback으로 추가합니다.

현재 한 이미지 안의 실행 순서는 다음과 같습니다.

```text
CPU SIFT/MAGSAC 완료
-> 이미지 중심 map 좌표와 zone 확인
-> RW/TW일 때만 GPU low_alt_hazards SAHI를 한 번 실행
-> UXO bbox center와 폭파구 bbox center/네 모서리를 H_low_to_map으로 변환
-> RW/TW polygon 내부 UXO/폭파구만 accept
-> MissionState에 병합
```

즉 `SIFT -> low_alt_hazards SAHI` 순차 실행입니다. 통합 모델 클래스는 `cluster`, `dumb`, `missile`, `crater_small`, `crater_medium`, `crater_big` 순서이며 모델 클래스가 폭파구 최종 크기를 결정합니다. world bbox 면적은 일치 여부를 확인하는 진단 metadata로만 사용합니다.

### 6. 시설 외벽 파손 2장 촬영 Flow

시설 외벽 파손은 사진 한 장만으로 zone과 파손 상태를 동시에 결정하지 않습니다. 반드시 연속된 두 장을 사용합니다.

첫 번째 사진은 위치 확인샷입니다.

```text
건물 바로 위에서 수직에 가깝게 촬영
-> SIFT/MAGSAC으로 map 위치 확인
-> 이미지 중심이 FA-xx polygon인지 확인
-> FacilityCloseupTarget(zone, world_cm, map_version, source_image_id) 생성
-> MissionState.pending_facility_closeup에 저장
-> 이 사진에는 파손 YOLO를 실행하지 않음
```

두 번째 사진은 외벽 파손샷입니다.

```text
DJI Neo 2 초점거리와 화면 구도를 고려해 대상 건물을 중앙에 두고 사각 촬영
-> 다음 비-overview 이미지가 inbox에 들어옴
-> pending target이 있으므로 SIFT 없이 FACILITY_CLOSEUP route
-> full-frame 단일 클래스 building YOLO 실행
-> 검출 bbox가 여러 개면 이미지 중앙을 포함하거나 중앙에 가장 가까운 건물 하나 선택
-> 선택 bbox를 확장하지 않고 이미지 경계로 clip한 그대로 crop
-> 검출 0개면 이미지 중앙 60% crop을 fallback으로 사용
-> crop의 종횡비를 유지한 채 짧은 축에 회색 여백을 더해 정사각형화
-> padded crop을 YOLO26n-cls normal/damage 분류기에 입력
-> confidence 0.70 미만이면 uncertain으로 기록하고 state 변경 없음
-> normal이면 기존 state를 그대로 유지
-> damage이면 target의 FA-xx zone을 destroy로 승격
-> 기존 state가 fire이면 fire > destroy 우선순위로 fire 유지
-> pending target은 한 번 소비하고 제거
```

overview 사진이 두 시설 사진 사이에 들어오면 overview를 우선 처리하고 target은 유지합니다. 그 다음 비-overview 이미지가 파손샷으로 소비됩니다. 촬영 순서가 어긋난 경우 target 취소/만료 정책은 아직 보강 대상입니다.

운영에서는 촬영자가 대상 건물을 화면 중앙에 두는 절차를 권위 있는 선택 신호로 사용합니다. 이미지 중앙이 bbox 안에 있으면 그 후보를 우선하고, 여러 후보가 중앙을 포함하면 bbox 중심 거리, confidence, 면적 순으로 결정합니다. 중앙을 포함하는 bbox가 없으면 bbox 영역까지의 거리가 가장 가까운 후보를 사용합니다. crop 결과는 resize 전에 원본 좌표계에서 만들며, 짧은 축 양쪽에 `pad_value: 114`를 대칭으로 넣어 `max(width, height)` 정사각형으로 만듭니다. 그 뒤 classifier가 512x512로 맞추므로 건물의 원래 비율과 전체 문맥이 먼저 보존됩니다. 512는 작은 파손 디테일을 위한 보수적 기본값이며, 현장 validation에서 384와 비교해도 pipeline 코드는 바뀌지 않습니다.

시설 학습 데이터도 명시적인 2단계로 준비합니다.

```text
1단계 building detection
근접 원본의 모든 건물을 Roboflow 등에서 building 1-class bbox 라벨링
-> facility_building detector 학습

2단계 condition classification
학습된 detector로 원본 추론
-> 운영과 동일한 중앙 포함/최근접 bbox 1개 저장
-> 각 bbox를 확장하지 않고 square padding 적용
-> crop을 사람이 damage/normal로 직접 라벨링
-> facility_condition classifier 학습
```

원본 전체 프레임의 정상/파손 라벨을 crop에 자동 승계하는 것은 기존 데이터 호환용일 뿐입니다. 새 현장 데이터는 `prepare_facility_crops --mode unlabeled`로 `dataset3_damage_only/raw`에 운영과 동일한 중앙 포함/최근접 crop 한 장과 manifest를 먼저 만들고, 실제 classifier 입력을 보고 사람이 라벨링합니다.

facility close-up에는 SAHI를 사용하지 않습니다. building은 작은 객체가 아니며, 파손 판정은 선택된 건물 crop 전체를 분류하는 문제입니다. 파손 스티커를 합성 paste하는 증강도 사용하지 않고 실제 정상/파손 건물 crop으로 학습합니다.

### 7. resident 모델과 역할 분리

여섯 weight는 서로 독립적이며 `start.json` 전에 각각 한 번 로드하고 warm-up합니다.

```text
overview_fire       models/overview_fire/best.pt
overview_damage     models/overview_damage/best.pt
overview_hazards    models/overview_hazards/best.pt
low_alt_hazards     models/low_alt_hazards/best.pt
facility_building   models/facility_building/best.pt
facility_condition  models/facility_condition/best.pt
```

고고도와 저고도 UXO/폭파구 tile 생성과 병합은 각각 독립된 detector가 공통 `SahiInferenceEngine`을 통해 수행합니다. 시설 두 모델은 `ResidentUltralyticsModel`을 통해 full-frame detection과 crop classification을 수행합니다.

기본 lifecycle은 여섯 모델을 모두 resident로 유지합니다. 두 overview classifier, 두 hazard detector, building detector, condition classifier 조합이며, 1024 SAHI activation이 idle model weight보다 큰 변동 요인입니다.

4000x3000 이미지는 1024 tile, overlap 20%에서 대략 20개 tile이 되고, batch 4면 약 5번의 tile forward로 처리됩니다. SAHI는 batch 4에서 CUDA OOM이 나면 2와 1로 자동 재시도하고, 추가 standard full-frame prediction은 기본적으로 끕니다. batch 1까지 실패하면 full-frame fallback으로 탐지 정확도를 조용히 낮추지 않고 해당 image를 실패 처리합니다.

실전 운영 기본값에서 dummy 결과는 만들지 않습니다. 어느 weight든 누락되거나 모델 class metadata가 config와 다르면 preflight 또는 model load 단계에서 실패합니다. 특히 classification 데이터 폴더는 Ultralytics `ImageFolder`의 알파벳순 규칙에 맞춰 `damage=0`, `normal=1`로 검증합니다.

여기서 batch는 여러 원본 사진을 한 번에 추론한다는 뜻이 아닙니다.

```text
여러 원본 사진: FIFO로 한 장씩 route
UXO 한 원본 사진 내부: SAHI tile 여러 개를 GPU batch로 추론
시설 한 원본 사진 내부: building full-frame 1회 + 선택 crop classification 1회
```

### 8. 여러 사진, overlap, CPU/GPU 정책

여러 원본 사진이 한꺼번에 들어오면 watcher thread는 모두 FIFO queue에 넣습니다. main consumer는 한 장씩 순차 처리하지만 watcher는 추론 중에도 다음 파일을 계속 발견할 수 있습니다.

CPU/GPU 실행 원칙:

- 원본 이미지 전처리와 SIFT/MAGSAC은 CPU 단계입니다.
- 최초 overview의 전역 SIFT cache 생성은 overview GPU 추론과 겹쳐 실행합니다.
- 위치 판정 후 low-alt hazards 모델 또는 시설 building+condition 모델 묶음만 실행합니다.
- fire 단일 overview 모델은 overview flow에서만 실행합니다.
- detector 모델은 실전 시작 전에 warm-up하고 메모리에 유지해 매 사진마다 다시 로드하지 않습니다.
- 정합 실패, FA 위치 확인샷, map 밖 사진에는 불필요한 GPU 추론을 실행하지 않습니다.

저고도 사진 overlap 때문에 같은 UXO가 여러 장에 잡히면 다음 기준으로 하나의 cluster에 병합합니다.

- 같은 zone이어야 함
- 대회 규칙에 따라 같은 zone에는 거리에 관계없이 cluster를 하나만 유지
- 대표 관측은 inlier 수, confidence, reprojection error를 비교해 선택
- source image 목록과 관측 횟수는 누적
- 새 사진에서 미검출됐다는 이유만으로 기존 UXO를 삭제하지 않음
- 사진에 포함되지 않거나 잘린 zone에 대해서도 부재 판정을 만들지 않음

즉 cluster는 객체 자체를 새로 생성하는 알고리즘이 아니라, overlap 촬영에서 같은 불발탄에 대한 여러 양성 관측을 묶는 state 단위입니다. 현재 정책은 positive-only이며 시간상 나중 사진을 자동 우선하지 않습니다.

폭파구도 positive-only입니다. 후속 저고도 사진이 비어 있어도 기존 양성을 지우지 않습니다. 같은 zone의 후보는 정합 inlier 수, confidence, 낮은 reprojection error 순으로 최선 관측을 선택하며 전체 최대 5개와 zone당 1개 제한을 적용합니다.

### 9. MissionState와 변경 JSON 전송

detector 결과를 곧바로 JSON으로 보내지 않습니다. 모든 결과는 먼저 `MissionState`에 병합합니다.

```text
MissionState
  - map_state / map_version
  - pending_low_alt
  - pending_facility_closeup
  - craters
  - facilities
  - uxo_clusters
  - runway_available_length
  - report_text
```

UXO 규칙:

- 불발탄은 RW/TW 구역 내부 결과만 저장
- 대회 규정상 한 구역에는 최대 1개
- 같은 구역의 중복 관측은 confidence와 geo quality 기준으로 대표값 갱신
- 추가 촬영으로 새 UXO가 확인되거나 종류/구역/개수가 달라지면 state 변경

현재 구현은 `uxo_one_per_zone: true`로 zone별 최대 1개를 강제합니다. 같은 zone에서 type이 다르게 검출되면 inlier 수, confidence, reprojection error 순으로 더 좋은 관측의 type을 대표값으로 사용합니다.

시설 규칙:

- `fire > destroy > normal` 우선순위 적용
- 근접샷에서 확인한 destroy/fire를 이후 overview normal이 덮어쓰지 않음
- 위치 확인샷은 시설 상태를 바꾸지 않고 target만 예약

JSON 전송:

```text
state update
-> 관련 JSON payload 생성
-> schema validation
-> stable hash 계산
-> 마지막 성공 payload hash와 비교
-> 다르면 immutable byte snapshot을 우선순위 전송 queue에 저장
-> 별도 worker가 서버 전송; 이미지 처리 thread는 대기하지 않음
-> 같으면 전송 생략
```

변경 관계:

- UXO 추가/종류/구역 변경: `uxo_detect.json`
- 활주로 UXO 개수 변경: `uxo_count.json`
- 폭파구 변경: `crater_detect.json`, `crater_count.json`, `runway_status.json`
- 시설 상태 변경: `facility_status.json`
- 첫 유효 RW/TW 저고도 분석에서 baseline을 전송하고, 이후 폭파구 개수/가용 길이/상태/운용 여부가 변경되면 `report.json`을 함께 갱신

`report.json`은 파일 이벤트 자체가 아니라 보고서에 실제로 포함되는 규칙 기반 값의 signature를 비교한다. 보고 시각은 생성된 문장에는 포함하지만 signature에서는 제외하여, 시간이 흘렀다는 이유로 Gemini를 다시 호출하지 않는다. 현재 보고서에 포함되지 않는 시설/UXO state만 바뀐 경우에도 재전송하지 않는다.

실전 기본값은 Gemini API를 사용합니다. 다만 이미지 처리 thread가 API를 기다리지 않도록 아래 경로를 비동기 worker로 실행합니다.

```text
overview state 확정
-> 코드가 보고 시각(년/월/일/시/분), 활주로 폭파구 개수, 가용 길이 계산
-> 길이 기준으로 정상/제한 운용/비상 운용/운용 불가와 운용 여부 확정
-> 검증 가능한 template report.json을 즉시 반영·전송
-> 구조화 summary의 immutable snapshot만 Gemini worker에 전달
-> active 요청 1개 + 가장 최신 pending 요청 1개만 유지
-> 50~100자, 보고 시각 포함, mission_code 일치 검증
-> 실패 시 1회 재시도
-> 계속 실패하면 동일한 규격의 규칙 기반 template 사용
-> report.json schema validation 후 전송
```

Gemini는 문장 생성에만 사용하며 폭파구 개수, 가용 길이, 활주로 상태를 재계산하지 않습니다. 생성 결과가 코드가 확정한 값을 누락하거나 길이/시각 규격을 위반하면 제출하지 않습니다. 대기 중 상태가 더 최신 버전으로 바뀌면 오래된 완료 결과도 main thread에서 폐기합니다. API key와 SDK는 실전 preflight에서 확인하고, 실행 중 timeout은 다음 사진 처리를 막지 않습니다.

2026-07-11 실제 API 검증에서 Gemini가 `폭파구`를 `분화구`로 바꾸는 사례가 한 차례 관찰됐습니다. 따라서 system prompt와 request prompt 모두에 `폭파구` 용어 고정을 명시했습니다. request prompt에는 공식 사전교육 PDF 35페이지의 서술형 작성예시를 50~100자 제한과 상태표에 맞게 축약한 입력/출력 쌍을 전달하며, 예시 값을 복사하지 말라고 명시합니다. 후처리는 시각, `폭파구`, 개수, 길이, 상태, 공식 운용 판단 문구가 summary와 정확히 일치하는지 검증합니다.

서버 전송 실패 시 background HTTP client가 재시도하고, 계속 실패하면 pending 목록과 `data/failed/`에 남겨 다음 이미지 처리 전과 종료 시 다시 시도합니다. outbox에는 항상 최신 JSON이 원자적으로 기록됩니다. 네트워크 전송은 이미지 처리 thread를 점유하지 않으며, `start.json`만 임무 시작 계약 때문에 동기 전송하고 실패하면 시작하지 않습니다.

### 10. 대회장 변경에 대비한 원칙

- marker ID와 실제 좌표는 config에서 변경
- RW/TW/FA polygon은 field map config에서 변경
- 전체-map/저고도 SIFT 특징 수와 MAGSAC threshold는 config에서 변경
- overview/low-alt hazards SAHI tile/batch/클래스별 confidence와 overview ROI/classification 설정은 config에서 변경
- detector와 classifier는 공통 interface 뒤에 두어 모델 교체가 router에 영향을 주지 않게 함
- router는 flow 선택만 하고 vision/model/JSON 세부 로직을 갖지 않음
- training과 calibration은 main event pipeline에서 import하거나 실행하지 않음
- 모든 실패는 route, image_id, geo quality, target, state change와 함께 로그로 남김
- 학습 시작 전 detection은 `data.yaml names`, classification은 ImageFolder 폴더명의 알파벳순 ID를 런타임 `class_map.yaml`과 비교하고 불일치하면 중단
- 입력 크기는 overview classifier 512, UXO 1024, building detector 640, condition classifier 512를 기본으로 두고 학습/추론 계약을 동일하게 유지
- 기본 weight 6개는 두 overview classifier, 두 hazard detector, building detector, condition classifier이며 FP16 resident 방식으로 유지

현장 우선 보강 순서는 다음입니다.

1. overview의 실제 경기장 ArUco ID/좌표와 polygon 확정
2. 실제 저고도 사진으로 SIFT/MAGSAC threshold 검증
3. overview 화재 manifest 검증으로 구역 단위 recall이 거의 100%인지 확인
4. 모델별 클래스 threshold, low-alt hazards SAHI batch, 시설 full-frame benchmark
5. facility target 취소/만료 및 잘못된 촬영 순서 복구
6. 실패 JSON과 마지막 성공 hash의 디스크 영속화

### 모델별 실전 추론 진단

`bda_pipeline.app.benchmark_model`은 한 번에 하나의 모델 흐름만 생성하고 실제 mission config와 factory를 재사용한다. overview는 원본 이미지/ArUco/BEV와 FA ROI 6-crop batch classification을 포함하고, UXO는 SAHI, facility close-up은 building detection과 condition classification 설정을 그대로 사용한다. SIFT와 router는 task 선택 속도에 해당하므로 모델 단독 진단에서 제외한다.

진단 JSON은 첫 load 추론, 후속 warm 추론, 전처리, P50/P95/최대 시간과 CUDA peak VRAM을 기록한다. 이 결과로 실제 대회장 GPU에서 180초 임무 여유를 실측하며, 시간에 따라 `imgsz`나 tile을 자동으로 낮추는 동적 저정밀 모드는 정확도 변동 위험 때문에 사용하지 않는다.

`bda_pipeline.app.validate_overview_fire`는 정답 FA zone manifest를 받아 같은 overview 전처리와 6-crop classifier를 실행한 뒤 zone별 TP/TN/FP/FN, recall/precision/F1, uncertain 비율과 이미지별 정확한 fire-zone 집합을 기록한다. 현장에서 `--min-recall 0.99 --min-precision 0.95 --max-uncertain-rate 0`을 통과해야 하며 threshold를 바꿀 때마다 다시 실행한다.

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
  - 전체-map SIFT cache, debug image, map matching에 사용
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

저고도 UXO/폭파구 통합 탐지에서는 이미지를 `warpPerspective`로 펴서 YOLO에 넣지 않습니다.

이유:

- UXO는 작고 폭파구 경계도 크기 진단에 쓰이므로 BEV warp 보간을 피합니다.
- 작은 물체가 흐려지거나 찌그러질 수 있습니다.
- YOLO 학습/추론 시점이 달라지면 성능이 흔들릴 수 있습니다.

low-alt 처리 흐름:

```text
low-alt image
-> 원본 이미지 전처리 (camera profile 미사용)
-> CPU: SIFT + USAC_MAGSAC으로 H_low_to_map 계산
-> map 중심 zone으로 UXO / 시설 위치 확인 / 무시 route 결정
-> RW/TW인 경우에만 원본 low-alt image에서 UXO YOLO/SAHI 실행
-> UXO bbox center만 H_low_to_map으로 world/map 좌표 변환
-> RW/TW polygon 내부면 accept
-> FA/building/map 밖이면 reject
```

여기서 Homography는 이미지를 YOLO용으로 펴기 위한 것이 아니라, YOLO가 찾은 bbox 중심점의 위치를 전체 map 좌표로 보내기 위한 좌표 변환 도구입니다.

### 3. 원본 이미지 사용 원칙

현재 운영 경로는 checkerboard calibration과 lens undistort를 사용하지 않습니다. ArUco 기반 BEV warp는 평면 Homography 변환이며 camera profile 없이 원본 사진에서 직접 계산합니다.

```yaml
event_pipeline:
  preprocessing:
    undistort_enabled: false
    required: false
```

따라서 event mode, 학습 데이터 준비, 현장 검증 도구는 모두 같은 원본 이미지 기준으로 동작합니다. `dji_neo2.yaml`은 생성하거나 배포할 필요가 없습니다.

calibration/undistort 모듈은 향후 별도 비교 실험에만 사용할 수 있는 선택 도구입니다. 운영 설정에서 명시적으로 활성화하지 않는 한 profile을 읽지 않으며 mission 처리에도 관여하지 않습니다.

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
│  │  - OverviewMap, GlobalMapFeatures, GeoMatchResult, UxoObservation 등
│  └─ mission_state.py
│     - map_state, pending_low_alt, crater/facility/uxo state 관리
│     - UXO cluster merge
│
├─ vision/
│  ├─ overview_map.py
│  │  - ArUco 4개 기반 overview Homography
│  │  - 5000 x 4000 BEV map 생성
│  ├─ global_map_features.py
│  │  - 전체 BEV SIFT descriptor cache 생성
│  ├─ low_alt_registration.py
│  │  - low-alt image와 전체 BEV 사이 SIFT + FLANN + USAC_MAGSAC 정합
│  ├─ map_geometry.py
│  │  - Homography 합성, point/polygon transform, footprint check
│  ├─ aruco_homography.py
│  │  - 기존 ArUco 탐지/일괄 Homography 유틸
│  ├─ facility_roi.py
│  │  - world cm 기준 FA-01~FA-06 ROI 검증, crop, square padding
│  └─ zone_mapper.py
│     - world cm 좌표를 RW/TW/FA zone으로 변환
│
├─ detectors/
│  ├─ image_classifier.py
│  │  - YOLO classification batch 결과와 클래스별 threshold 공통 해석
│  ├─ overview_fire_classifier.py
│  │  - BEV의 FA ROI 6개를 fire1/fire2/nonfire로 한 번에 분류
│  │  - crop zone metadata를 시설 상태에 연결
│  ├─ crater_sizing.py
│  │  - bbox 모서리의 world cm 변환 및 크기 규칙
│  ├─ facility_closeup_detector.py
│  │  - 근접 사각(오블리크) 파손 이진 탐지, zone은 pending target에서 가져옴
│  └─ sahi_low_alt_hazards_detector.py
│     - low-alt UXO/폭파구 6-class sliced inference wrapper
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
7. 원본 이미지 전처리
8. ArUco 탐지
9. expected ArUco 4개 있으면 overview
10. marker가 없고 facility target이 있으면 facility-closeup
11. marker와 target이 없으면 SIFT/MAGSAC geolocation
12. geolocation zone에 따라 FA 위치 확인 또는 RW/TW UXO flow
```

overview:

```text
1. H_overview_to_world_cm 계산
2. 첫 유효 overview이면 5000 x 4000 기준 BEV를 생성하고 고정
3. 첫 유효 overview에서만 전체 BEV SIFT descriptor/FLANN index cache 생성
4. 후속 overview이면 동일 좌표계의 임시 BEV만 생성
5. BEV 전체에서 crater_small/crater_medium/crater_big/fire detector 1회 실행
6. crater 클래스에서 small/medium/big 직접 매핑
7. crater는 RW/TW, fire는 FA polygon 내부 결과만 MissionState에 반영
8. 변경 JSON만 저장/전송
9. 첫 기준 map 생성 시에만 pending low-alt 재처리
```

low-alt (ArUco 4개 없음):

```text
1. 유효한 overview map이 없으면 initial overview required 오류로 거부
2. 저고도 SIFT와 전체 BEV FLANN matching 1회
3. USAC_MAGSAC으로 H_low_to_bev_px 계산 및 inlier coverage 검증
4. scale inverse를 붙여 H_low_to_world_cm 계산
6. 정합 실패면 detector 없이 geo_failed 기록
7. 정합 성공 후 이미지 중심의 world zone 판정
8a. FA zone:
    - 현재 사진을 시설 위치 확인샷으로 기록
    - 다음 비-overview 이미지 한 장을 해당 FA의 close-up으로 예약
8b. RW/TW zone:
    - low_alt_hazards SAHI를 한 번 실행
    - UXO 중심과 폭파구 중심/네 모서리를 H_low_to_world_cm으로 변환
    - RW/TW 내부만 accept하고 UXO cluster/폭파구/활주로 state 갱신
8c. 그 외 zone: detector 실행 없이 종료
9. 예약된 다음 이미지에서는 SIFT 없이 facility-closeup 2단계 추론 실행
10. 변경 JSON만 저장/전송
```

## 설정 추적 포인트

현장에서 가장 먼저 볼 설정:

```yaml
event_pipeline:
  map_scale_px_per_cm: 10
  overview:
    expected_aruco_ids: [1, 2, 3, 4]
    update_policy: first_valid
  preprocessing:
    undistort_enabled: false
    required: false
  registration:
    map_sift_nfeatures: 12000
    low_sift_nfeatures: 4000
    min_good_matches: 50
    min_inliers: 35
    min_inlier_ratio: 0.25
    max_reprojection_error_px: 5.0
    min_inlier_coverage_ratio: 0.30
  facility_closeup:
    sahi:
      slice_height: 1024
      slice_width: 1024
      batch_size: 4
  sahi_low_alt_hazards:
    slice_height: 1024
    slice_width: 1024
    conf: 0.20
  state:
    uxo_one_per_zone: true
    uxo_merge_distance_cm: 30.0
```

경기장 구조가 바뀌면:

```text
configs/field_map.yaml
```

ArUco 위치, RW/TW/FA polygon, 실제 활주로 길이 단위를 여기서 조정합니다.

## 2026-07-10 신규 논의: 시설물 근접 사각 촬영 라우팅

### 배경

현재 구조는 이미지를 ArUco marker 검출 결과만으로 두 갈래로 분기한다.

```text
image -> ArUco 4개 검출? -> overview (overview_fire 실행)
       -> 아니면       -> low-alt (SIFT/MAGSAC 정합 -> low_alt_hazards detector)
```

문제: 당시에는 시설 상태를 overview 전용 모델 하나로 처리하려 했다. 2026-07-10 팀 회의 결론상, 시설물 옆면 파손은 top-down 이미지만으로는 잘 안 보이고 근접 사각 촬영이 있어야 판정 가능하다. 현행 설계에서는 overview의 `fire`와 근접 촬영의 `destroy`를 분리한다.

### 제안: 3번째 라우팅 분기

```text
image
-> ArUco 4개 검출? -> overview (기존과 동일)
-> 아니면: gimbal pitch metadata 확인
   -> |pitch| > threshold(예: 30도) -> facility_closeup 처리 (신규)
   -> 그 외                        -> 기존 low-alt(UXO) 처리
```

`facility_closeup` 처리안:

- 근접 파손 판정 전용 `facility_closeup` 모델
- zone 판정은 homography 좌표 변환이 아니라, 근접 촬영 시점에 알려진 FA-xx 대상 힌트(직전 overview에서 확인된 상태/최근 접근 zone 등)로 결정. 근접 촬영은 피사체가 화면을 꽉 채워 SIFT 정합이 어려울 수 있음.

### 리스크 / 착수 전 확인 필요

- DJI Neo2 사진 EXIF/XMP에 gimbal pitch 값이 실제로 기록되는지 미확인 상태. 실기체 샘플 사진으로 `exiftool` 돌려서 `XMP:GimbalPitchDegree` 류 필드 존재 여부부터 확인해야 함. 없으면 각도 기반 라우팅 자체가 불가능.
- 메타데이터가 없을 경우 대안으로 "비행 순서/웨이포인트 기준 판단"을 고려할 수 있으나, `rules-summary.md` 8절에 "사전 정의된 좌표나 순서 동작만으로 결과를 생성하는 방식은 제한/실격 대상"이라는 규정이 있어 신중하게 접근해야 함 (드론 자동비행 동작 자체를 의미하는 조항으로 보이나, 유사 리스크로 봐서 순서 하드코딩은 최소화하는 방향이 안전).
- 대안 2: 이미지의 시각적 특징(피사체 크기 비율, overview map 매칭 실패 여부 등)으로 nadir/oblique를 휴리스틱 판별.

## 2026-07-10 과거 기록: 정합 실패 기반 시설 라우팅 (현재 폐기)

### 짐벌 메타데이터 확인 불가 상태

DJI Neo2 실촬영 샘플이 아직 없어 EXIF/XMP에 gimbal pitch가 기록되는지 이 시점에는 검증 불가. 대회 당일 실기체 샘플로 우선 확인하고, 있으면 아래 대체 방식 대신 메타데이터 기반 라우팅으로 즉시 전환.

### 당시 채택안: SIFT/MAGSAC 정합 실패 신호 재사용

새 CV 모듈(LSD 기반 소실점 pitch 추정)을 만들기보다, 기존 `vision/low_alt_registration.py`의 `LowAltRegistrar.estimate()`가 반환하는 `GeoMatchResult(ok=False, reason=...)`를 오블리크(근접 사각) 촬영 판별 신호로 우선 재사용한다. 지면 평면 가정이 깨지는 오블리크 사진은 BEV맵과의 SIFT/MAGSAC 정합이 자연스럽게 실패하므로, 별도 각도 추정 없이 "ArUco 4개 없음 + 정합 실패"만으로 근접 사각 촬영 여부를 1차 판별할 수 있다.

```text
image
-> ArUco 4개 검출? -> overview
-> 아니면: low_alt_registration 시도
   -> 정합 성공(ok=True) -> low-alt hazards 처리
   -> 정합 실패(ok=False) -> facility_closeup 처리 (1차 판별)
```

정합 실패 기준만으로 오탐(진짜 저고도 RW/TW 사진인데 정합 실패)이 많이 발생하면, 그때 LSD 기반 수직 소실점 pitch 추정을 보조 신호로 추가 검토. gimbal 메타데이터가 있으면 이 전체를 대체.

### facility_closeup 처리: 건물 외형 식별 방식 반려, "직전 수직 확인샷" 방식으로 확정 (2026-07-11)

**반려**: "건물 외형(관제탑/레이더/격납고/일반건물1/일반건물2/무기고)으로 종류를 식별" 방식은 반려한다. 일반건물1/일반건물2가 겉모습이 완전히 동일하여 시각적으로 구분이 불가능함을 확인했다. YOLO 건물외형 분류나 SIFT 보조 판별로도 원천적으로 풀 수 없는 문제이므로, 건물 종류 식별 자체를 시도하지 않는다.

**확정 방식**: 촬영 절차를 "그 위치에서 짐벌을 기울이기 직전에 반드시 수직(nadir) 확인샷을 한 장 찍어 좌표를 계산하고, 그 직후 짐벌을 기울여 파손샷을 찍는다"로 못박는다. 즉:

```text
1. 시설물 근처에서 수직 확인샷 촬영
   -> ArUco 4개 없음 + low_alt_registration 정합 성공(ok=True)
   -> 기존 low-alt 경로와 동일하게 처리되고, 성공한 world 좌표를
      MissionState.last_known_position(좌표 + timestamp)로 갱신
2. 곧바로 짐벌을 기울여 파손 사각샷 촬영
   -> ArUco 4개 없음 + 정합 실패(ok=False, 지면 평면 가정이 깨짐)
   -> facility_closeup 처리로 라우팅
   -> last_known_position이 짧은 시간 이내(기본 5초, config)에 기록되어 있으면
      그 좌표를 zone_mapper(최근접 폴백 포함)로 판정해 FA-xx에 매핑
   -> 유효한 최근 위치가 없으면 zone 판정 불가로 로그만 남기고 스킵
```

### 시설 상태 병합 정책

규정: "파손과 화재가 동시에 발생한 시설물은 화재 상태로 최종 판정" (rules-summary.md). `configs/class_map.yaml`의 `facility.status_priority`(fire=3 > destroy=2 > normal=1)로 이를 구현했고, `MissionState.apply_facility_closeup()`은 이미 이 우선순위로 다운그레이드를 막는다.

`MissionState.update_overview_classifications()`는 accepted 고고도 결과를 crop의 zone 단위로 기존 시설 상태와 병합합니다. `fire1`과 `fire2`는 상태를 `fire`로 올리고 `nonfire`는 `normal` 관측으로 취급하며, `apply_facility_closeup`과 `_facility_status_priority()`가 같은 `fire > destroy > normal` 우선순위를 사용하므로 후속 overview가 기존 fire나 근접 촬영의 destroy를 낮추지 않습니다. uncertain은 후속 overview에서 갱신하지 않습니다. 고고도 hazard 결과와 저고도 hazard 결과는 모두 별도의 `update_uxos()`와 `update_craters()`를 통해 같은 상태에 병합합니다.

이 방식은 homography로 사각샷 자체의 좌표를 직접 계산하지 않는다(오블리크 샷은 지면 평면 가정이 깨져 부정확함). 대신 "직전 수직샷의 좌표를 그대로 이어받는다"는 촬영 절차 규칙으로 위치를 확정한다. 위치(zone) 판단과 사진 종류(파손샷인지) 판단은 역할을 분리한다: 정합 성공/실패는 "이 사진이 기울어져서 바닥이 안 보이는지"를 직접 보는 신호라 사진 종류 판별에 쓰고, zone은 별도로 last_known_position에서만 가져온다.

**2026-07-13 폐기**: 근접 원본에서 파손 bbox를 직접 검출하던 이진 detection 방식은 사용하지 않는다. 현재 방식은 문서 상단 6절의 `building detection -> 중앙 포함/최근접 bbox crop -> normal/damage classification`이다.

이로써 이전 논의의 "gimbal pitch 메타데이터"와 "건물 외형 식별" 두 갈래 모두 대체됐다. 단, DJI Neo2 실기체 샘플로 gimbal pitch 메타데이터가 실제 기록되는지는 여전히 확인 전이며, 확인되면 촬영 절차 의존 없이 메타데이터 기반 판별로 전환할 수 있는 여지는 남겨둔다.

### 명시적으로 반려/보류한 것

- 저고도 정합을 활주로/유도로 후보 crop 반복 비교로 바꾸는 것: 반려. 전체 BEV descriptor cache와 단일 FLANN/MAGSAC을 유지한다.
- 고고도 overview의 불발탄/폭파구 탐지: 2026-07-15 보류 해제. 핀 BEV의 RW/TW 5000x2400 crop에 별도 `overview_hazards` SAHI를 적용한다.
- "구간당 불발탄 최대 1개"는 `uxo_one_per_zone` config로 분리하고 현재 `true`로 확정.
- 건물 외형(종류)으로 시설물을 식별하는 방식: 반려. 위 참고.

## 앞으로 계속 추적할 TODO

- 원본 DJI 촬영 이미지로 ArUco/BEV/SIFT/YOLO 현장 검증
- overview MAP 경계는 네 ArUco 중심이 아니라 각 마커의 바깥 방향 모서리 4점을 사용하며, `event_pipeline.overview.use_marker_corners: true`로 고정
- 실제 대회장 BEV map에서 전체-map SIFT 특징 수와 정합 threshold 튜닝
- SIFT/MAGSAC threshold 현장 이미지 기준으로 조정
- low-alt geo 실패 이미지 재처리/리포트 강화
- 서로 다른 zone 경계 부근에서 동일 UXO가 양쪽으로 흔들리는 사례 검증
- SAHI tile size, overlap, confidence GPU 속도 기준 튜닝
- DJI Neo2 실제 촬영 파일 메타데이터(exiftool)로 gimbal pitch 필드 존재 여부 확인 (확인되면 촬영 절차 의존 없이 메타데이터 기반 판별로 전환 검토)
- facility_closeup 모델 weight 확보 및 학습 (실전 weight 필수)
- 시설 위치 확인샷과 다음 close-up 사이 촬영 순서가 어긋나는 사례 검증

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
3. 원본 이미지 전처리
4. ArUco marker 탐지
5. ArUco 예상 ID 4개가 보이면 overview flow
6. 예약된 facility target이 있으면 다음 사진을 facility-closeup flow로 전달
7. 예약이 없으면 SIFT/MAGSAC 정합 시도
8. 정합 위치가 FA이면 다음 사진을 해당 FA 근접샷으로 예약
9. 정합 위치가 RW/TW이면 low-alt hazards SAHI flow 실행
10. 정합 실패면 detector를 실행하지 않고 로그 저장
```

현재 통합된 라우팅은 아래와 같습니다.

```text
new image
-> image router
   -> ArUco 4개 검출
      -> high-alt overview / top-view flow
   -> ArUco 4개 미검출 + facility target 예약됨
      -> building exterior damage SAHI flow
   -> ArUco 4개 미검출 + 예약 없음
      -> SIFT/MAGSAC geolocation
         -> FA: 다음 사진을 facility close-up으로 예약
         -> RW/TW: low-alt UXO/폭파구 통합 SAHI flow
         -> 정합 실패/기타 구역: detector 없이 종료
```

정합 실패를 근접 사각 촬영 신호로 사용하지 않습니다. 시설물 근접 촬영 여부는 직전 FA 위치 확인샷이 만든 명시적인 pending target으로만 결정합니다.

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

과거 구현 기록:

```text
첫 이미지에서 ArUco 4개가 보이면 overview flow 정상 실행
첫 이미지에서 ArUco 4개가 안 보이면 low-alt flow로 들어감
하지만 유효한 map_state가 없으므로 pending_low_alt에 저장됨
```

현행 구현은 flag 없이 첫 기준 map 전 비-overview 이미지를 항상 명시적으로 거부합니다.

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

당시 구현 상태는 현재 권위 있는 설계가 아닙니다. 현행 구현은 문서 상단 흐름처럼 첫 overview에서 reference map과 SIFT cache를 만들고, 5000x4000 BEV의 FA ROI 6개를 fire/damage classifier에 batch로 입력합니다. 이어 RW/TW 5000x2400 crop에서 별도 `overview_hazards` SAHI를 실행합니다. 저고도 사진은 기존처럼 정합 후 별도 `low_alt_hazards` SAHI를 사용하며 두 경로의 결과를 같은 상태에 병합합니다.

### 2. Low-Alt UXO Flow

운영:

```text
1. overview map 생성 후 드론이 저고도로 하강
2. 활주로/유도로를 적당한 overlap을 두고 여러 장 촬영
3. SIFT + USAC_MAGSAC으로 현재 저고도 사진이 전체 BEV map의 어느 위치인지 먼저 정합
4. 중심 위치가 RW/TW인 사진에만 UXO YOLO + SAHI sliced inference 수행
5. UXO bbox center를 전체 map 좌표로 변환
6. RW/TW polygon hit-test
7. MissionState 갱신
8. 이전 state와 달라졌으면 JSON 재전송
```

현재 구현 상태:

```text
구현됨:
  - low-alt image 입력
  - 유효한 BEV map이 없으면 initial overview required 오류
  - 전체 BEV cache와 low-alt image 사이 SIFT + FLANN + USAC_MAGSAC 정합
  - H_low_to_crop_px -> H_low_to_bev_px -> H_low_to_world_cm 합성
  - SAHI-style UXO detector wrapper
  - bbox center를 world/map 좌표로 변환
  - RW/TW polygon 내부만 accept
  - UXO zone별 단일 cluster 기반 MissionState 갱신
  - 미검출을 삭제 신호로 사용하지 않는 positive-only 누적
  - 변경 JSON만 hash 비교 후 전송

구현됨:
  - overlap된 여러 이미지의 동일 zone UXO를 하나의 cluster로 병합
  - 관측 품질 비교는 inlier_count, confidence, reprojection_error 기준
  - 다른 type이 검출되어도 zone당 최종 대표값 하나만 유지

미구현 또는 보강 필요:
  - zone 경계 좌표 흔들림으로 동일 UXO가 인접 zone에 중복되는 경우의 현장 검증
  - geo 실패 이미지 재처리 정책 고도화
```

### 3. Building Exterior Damage Flow (현행 2단계 판별로 갱신)

운영:

```text
1. 사람이 육안으로 외벽 파손 위치 확인
2. 드론이 해당 건물 근처로 이동
3. 수직 확인샷을 먼저 촬영해 last_known_position과 FA zone 확보
4. 짐벌을 약 30도 정도 기울여 외벽과 파손 부위를 촬영
5. 다음 비-overview 이미지에서 단일 클래스 building detector 실행
6. 중앙 포함/최근접 bbox를 확장하지 않고 그대로 crop해 normal/damage classifier 실행
7. damage이면 직전 FA zone 상태를 destroy로 병합하며 기존 fire는 유지
8. MissionState 갱신 후 변경 JSON 전송
```

초기 제안은 건물 ID와 damage를 한 모델에서 함께 식별하는 방식이었습니다.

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

하지만 일반건물처럼 외형이 같은 시설을 영상만으로 구분하기 어렵기 때문에 이 방식은 반려했습니다. 현재 구현 상태는 다음과 같습니다.

```text
구현됨:
  - 전체 BEV 정합 결과의 중심 좌표로 FA 위치 확인
  - 정합 성공한 이미지 중심이 FA이면 FacilityCloseupTarget 저장
  - 다음 비-overview 이미지 한 장을 facility_closeup flow로 라우팅
  - 근접샷 파손/정상 SAHI detector와 실전 fail-fast
  - target의 확정 FA zone을 detector 결과에 적용
  - fire > destroy > normal 우선순위로 시설 상태 병합
  - facility_status.json 변경 전송

보강 필요:
  - 실제 facility_closeup 모델 weight 학습/배치
  - 위치 확인샷과 근접샷 촬영 순서가 어긋났을 때 target 취소 정책
  - 시설 경계에서 중심점 zone 판정 현장 튜닝
```

구현 위치:

```text
bda_pipeline/pipeline/event_pipeline.py
  - SIFT 결과 zone에 따른 detector dispatch

bda_pipeline/pipeline/image_router.py
  - overview / geolocate / pending facility-closeup 1차 routing

bda_pipeline/detectors/facility_closeup_detector.py
  - 근접샷 파손 이진 detector

bda_pipeline/vision/zone_mapper.py
  - 최근접 FA zone fallback

bda_pipeline/core/mission_state.py
  - pending FacilityCloseupTarget과 facility status 병합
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
  - global_map_features (pipeline cache)
  - pending_low_alt
  - pending_facility_closeup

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
  - 정식 상태값은 normal / destroy / fire만 사용
  - fire > destroy > normal 우선순위를 class_map으로 관리
```

## 현재 아이디어 대비 구현 커버리지

| 항목 | 현재 상태 | 비고 |
| --- | --- | --- |
| 중앙 라우터 | 구현 | `ImageRouter` + SIFT 이후 zone dispatch |
| local inbox 지속 감시 | 구현 | 안정화 검사 후 별도 watcher thread에서 FIFO queue 적재 |
| 다중 이미지 동시 유입 | 구현 | 모든 완성 이미지를 queue에 넣고 라우터는 순차 처리 |
| 첫 이미지 overview 강제 | 구현 | 기준 map 전 비-overview 입력은 명시적으로 실패 |
| ArUco 4개 overview 판별 | 구현 | `OverviewMapBuilder.is_overview()` |
| Homography 기반 BEV map | 구현 | 500x400cm, scale 10 -> 5000x4000px |
| 전체 BEV SIFT cache | 구현 | map 갱신 시 descriptor/FLANN index 1회 생성 |
| 단일 global map 정합 | 구현 | 저고도 사진마다 FLANN/MAGSAC 각 1회 |
| overview 화재 YOLO | 구현 | BEV FA ROI 6-crop `fire1/fire2/nonfire` batch classification, 두 fire subtype을 최종 fire로 통합 |
| overview UXO/폭파구 YOLO + SAHI | 구현 | 핀 BEV의 RW/TW 5000x2400 crop, 전체 BEV 좌표 복원 후 zone filter |
| low-alt UXO/폭파구 YOLO + SAHI | 구현 | `SahiLowAltHazardsDetector` 6클래스 단일 pass |
| low-alt SIFT + USAC_MAGSAC | 구현 | `LowAltRegistrar` |
| bbox map 좌표 변환 | 구현 | UXO 중심과 폭파구 중심/네 모서리에 `H_low_to_world_cm` 사용 |
| RW/TW 내부 hazard만 반영 | 구현 | zone prefix filter |
| overlap 이미지 UXO merge | 구현 | 같은 zone의 양성 관측을 하나의 cluster로 병합 |
| 한 구간 UXO 최대 1개 | 구현 | `uxo_one_per_zone: true` |
| 변경 시 JSON 재전송 | 구현 | 성공 hash 비교, 실패 payload pending 재시도 |
| 전송 중 이미지 처리 지속 | 구현 | start 외 JSON은 immutable snapshot priority queue에서 비동기 전송 |
| 실전 fail-fast preflight | 구현 | 모델/카메라/schema/native/CUDA/mission code 검사 후 start 허용 |
| 180초 종료 여유 | 구현 | 172초 사진 소비 종료 후 pending upload flush, 설정 가능 |
| 모델 선로딩/warm-up | 구현 | 여섯 모델을 start 전에 실제 blank inference로 초기화 |
| 건물 외벽 파손 flow | 구현 | FA 위치 확인샷 -> building bbox -> margin/padding crop -> classification, 실제 weight 필요 |
| tilted camera 판별 | 불필요 | 촬영 순서 기반 pending target을 사용 |

## 남은 현장 검증 우선순위

1. 실제 ArUco ID/좌표와 RW/TW/FA polygon을 공식 맵에 맞춰 확정
2. 동일 해상도의 실제 카메라 profile 생성 및 왜곡 보정 오차 확인
3. 세 데이터셋 학습, 실제 weight 배치, class metadata/order 확인
4. 대회장 GPU에서 모델별 P95/최대 처리 시간과 VRAM을 benchmark해 `finalize_reserve_sec` 확정
5. 실제 저고도 사진으로 SIFT/MAGSAC threshold와 zone 경계 중복 오차 검증
6. 공식 서버 주소·multipart field·샘플 JSON 확인 후 TCP 점검, 실제 `start.json`은 본 임무에서만 전송
