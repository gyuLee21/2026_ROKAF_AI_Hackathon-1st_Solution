# Field Workbench

이 폴더는 전체 대회 파이프라인을 실행하기 전에 실제 사진과 모델을 단계별로 확인하는 독립 도구입니다.

```text
입력: 사용자가 CLI에 지정한 사진, dataset, model/config 경로
출력: runs/field_workbench/<시각>/<명령>/ 아래 annotated 이미지와 JSON
사용하지 않음: 서버 전송, start.json, MissionState, Gemini, inbox 감시
```

모든 Python 실행 파일 첫 docstring에 필요한 입력 경로, 결과 저장 경로, 확인 목적이 적혀 있습니다. 실제 대회 설정과 같은 함수를 사용하려면 `--config configs/venue.yaml`을 지정합니다.

## 권장 실행 순서

```text
1. tile-uxo          저고도 UXO dataset을 SAHI 크기로 분할
2. prepare-facility  학습된 building detector로 수동 분류용 crop 생성
3. train             각 모델을 개별 학습
4. model-val         base YOLO precision/recall/mAP 확인
5. model-check       실제 full-frame/SAHI/분류/통합 추론 결과 확인
6. overview-check    ArUco ID와 고고도 BEV 전후 비교
7. registration-check 저고도 SIFT 위치와 전체 map footprint 확인
8. uxo-map-check     UXO bbox 중심의 world 좌표와 RW/TW zone 확인
9. routing-check     촬영 순서별 route 확인
10. 기존 preflight 후 run_mission 실행
```

## 1. UXO dataset tiling

원본 dataset은 수정하지 않습니다. 출력 폴더는 새 경로여야 합니다.

```powershell
python -m field_workbench tile-uxo `
  --config configs/venue.yaml `
  --data data/datasets/uxo/data.yaml `
  --out data/datasets/uxo_tiled
```

확인할 결과:

```text
data/datasets/uxo_tiled/data.yaml
data/datasets/uxo_tiled/tiling_report.json
data/datasets/uxo_tiled/preview/*.jpg
```

기본 tile/overlap은 `event_pipeline.sahi_uxo`와 같고, bbox visibility 50% 이상을 유지합니다. 빈 tile은 `--keep-empty`를 명시한 경우만 저장합니다.

## 2. 시설 classification crop 준비

building detector를 학습한 뒤, 전체 mission과 서버를 실행하지 않고 실제 classifier 입력만 생성합니다.

```powershell
python -m bda_pipeline.app.prepare_facility_crops `
  --source data/labeling/dataset3_damage_only/facility_condition_raw `
  --mode unlabeled `
  --out data/labeling/dataset3_damage_only/facility_condition_crops `
  --config configs/venue.yaml
```

`unlabeled/`에는 `undistort -> building 검출 -> 최대 면적 bbox -> margin -> 정사각형 padding`을 거친 PNG가 저장됩니다. `crop_manifest.json`에서 선택 bbox, fallback, 원본 crop 크기, padding을 검수한 뒤 사람이 crop을 `damage/normal`로 분류합니다. 이 단계는 detector 학습과 classifier 학습 사이에 있으며 MissionState, JSON, Gemini, 서버를 호출하지 않습니다.

## 3. 모델별 학습

```powershell
python -m field_workbench train --task overview_damage --data data/datasets/overview_damage/data.yaml
python -m field_workbench train --task uxo --data data/datasets/uxo_tiled/data.yaml
python -m field_workbench train --task facility_building --data data/datasets/facility_building/data.yaml
python -m field_workbench train --task facility_condition --data data/datasets/facility_condition
```

학습을 시작하지 않고 경로와 class 순서만 확인:

```powershell
python -m field_workbench train --task uxo --data data/datasets/uxo_tiled/data.yaml --dry-run
```

각 학습은 timestamp가 포함된 별도 Ultralytics run 폴더를 사용합니다. train plot/weights와 별도로 워크벤치 `result.json`에 job, 모든 생성 artifact, best weight, 배포 weight 경로가 저장됩니다. 배포용 `models/*/best.pt`만 해당 task의 최신 학습 결과로 갱신됩니다.

## 4. 모델 정량 및 직접 추론 확인

Base YOLO dataset 정량 평가(SAHI 사용 안 함):

```powershell
python -m field_workbench model-val --config configs/venue.yaml --task uxo --data data/datasets/uxo_tiled/data.yaml
python -m field_workbench model-val --config configs/venue.yaml --task facility_building --data data/datasets/facility_building/data.yaml
python -m field_workbench model-val --config configs/venue.yaml --task facility_condition --data data/datasets/facility_condition
```

실전 추론 방식으로 실제 사진 확인:

```powershell
python -m field_workbench model-check --config configs/venue.yaml --task overview_damage --images data/venue_validation/overview
python -m field_workbench model-check --config configs/venue.yaml --task uxo --images data/venue_validation/low_alt_uxo
python -m field_workbench model-check --config configs/venue.yaml --task facility_building --images data/venue_validation/facility_closeup
python -m field_workbench model-check --config configs/venue.yaml --task facility_condition --images data/datasets/facility_condition/val
python -m field_workbench model-check --config configs/venue.yaml --task facility_closeup --images data/venue_validation/facility_closeup
```

`benchmark.json`의 `inference_strategy.mode`을 확인합니다.

```text
overview_damage: full_frame_bev
uxo: sahi
facility_building: full_frame_building_detection
facility_condition: classification_crop
facility_closeup: building_detect_largest_crop_classify
```

`annotated/`에는 직접 추론 결과가 저장됩니다. 통합 close-up 점검은 모든 building 후보, 최대 면적 선택 bbox, margin bbox, 분류 결과를 한 화면에 표시하고 실제 square-padded 분류 입력은 `crops/`에 별도로 저장합니다. JSON에는 fallback 여부, crop padding, 클래스별 확률, 단계별 처리시간과 VRAM이 포함됩니다. SAHI tile grid는 UXO에서만 생성합니다.

## 5. 고고도 ArUco와 BEV 확인

```powershell
python -m field_workbench overview-check `
  --config configs/venue.yaml `
  --image data/venue_validation/overview/overview_01.jpg
```

`03_aruco_markers.jpg`에서 ID/모서리/누락 marker를, `05_before_after.jpg`에서 원본과 zone이 표시된 BEV를 비교합니다.

## 6. 저고도 SIFT 위치 확인

```powershell
python -m field_workbench registration-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_uxo/low_01.jpg
```

`03_sift_inlier_matches.jpg`와 `04_low_alt_on_full_map.jpg`를 확인합니다. `result.json`에는 inlier, reprojection error, 저고도 중심 world 좌표와 zone이 저장됩니다.

## 7. UXO 좌표와 구역 확인

```powershell
python -m field_workbench uxo-map-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_uxo/low_01.jpg
```

UXO SAHI bbox가 저고도 사진에 표시되고, 각 중심점이 전체 BEV의 어느 zone으로 이동했는지 별도 이미지와 JSON으로 저장됩니다. RW/TW가 아니면 빨간색과 `accepted: false`로 남습니다.

## 8. 라우팅 순서 확인

`examples/routing_manifest.yaml`을 복사하고 실제 사진과 예상 route를 적습니다.

```powershell
Copy-Item field_workbench/examples/routing_manifest.yaml field_workbench/routing_manifest.local.yaml
python -m field_workbench routing-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --manifest field_workbench/routing_manifest.local.yaml
```

가능한 예상 route:

```text
overview
facility_position
facility_closeup
uxo
ignored_geo_failure
ignored_outside
```

이 명령은 모델을 실행하지 않으며 `result.json`과 `annotated/`에서 촬영 순서 및 pending facility 상태 전환만 확인합니다.
