# Field Workbench

전체 event mission을 실행하기 전에 실제 사진, 데이터셋, 모델을 단계별로 확인하는
독립 도구입니다. 결과는 `runs/field_workbench/<시각>/` 아래에 저장하며 서버 전송,
MissionState, Gemini, inbox 감시는 실행하지 않습니다.

## 설정 준비

clean clone에는 로컬 현장 설정인 `configs/venue.yaml`이 없습니다. 아래 명령으로 예시를 복사해 현장 값만 수정하거나, 각 명령의 `--config`에 `configs/mission.yaml`을 지정합니다.

```powershell
Copy-Item configs/venue.example.yaml configs/venue.yaml
```

## 권장 순서

```text
1. tile-low-alt-hazards    저고도 통합 데이터셋을 SAHI 크기로 분할
2. prepare-facility-crops  시설 classification용 crop 생성
3. overview-fire-prepare / overview-fire-finalize / overview-fire-compare
4. overview-damage-prepare / overview-damage-finalize
5. train                   모델별 학습 또는 dry-run
6. model-val               base YOLO 정량 평가
7. model-check             실전 full-frame/SAHI 추론 확인
8. overview-check          ArUco와 고고도 BEV 확인
9. registration-check      저고도 SIFT 정합 확인
10. low-alt-hazards-map-check 통합 탐지의 world 좌표와 zone 확인
11. routing-check          촬영 순서별 route 확인
12. runtime preflight 후 event mission 실행
```

## 1. 저고도 통합 데이터셋 tiling

원본은 수정하지 않으며 출력은 새 경로여야 합니다.

```powershell
python -m field_workbench tile-low-alt-hazards `
  --config configs/venue.yaml `
  --data data/datasets/low_alt_hazards/data.yaml `
  --out data/datasets/low_alt_hazards_tiled
```

기본 tile/overlap은 `event_pipeline.sahi_low_alt_hazards`와 같습니다. UXO 3종과
폭파구 3종의 정확한 클래스 순서를 검사하며, 경계 bbox는 visibility 50% 이상만
유지합니다. 빈 tile은 `--keep-empty`를 지정한 경우 저장합니다.

## 2. 시설 classification crop 준비

```powershell
python -m bda_pipeline.app.prepare_facility_crops `
  --source data/datasets/facility_building `
  --mode unlabeled `
  --out data/labeling/dataset3_damage_only `
  --config configs/venue.yaml
```

학습 데이터 준비와 실제 임무 파이프라인은 모두 이미지 중앙을 포함하거나 중앙에 가장 가까운 bbox 1개만 사용합니다. train/valid/test 원본의 crop은 `dataset3_damage_only/raw` 한 폴더에 저장합니다.

## 3. 모델별 학습

```powershell
python -m field_workbench train --task overview_fire --data data/datasets/overview_fire
python -m field_workbench train --task overview_damage --data data/datasets/overview_damage
python -m field_workbench train --task low_alt_hazards --data data/datasets/low_alt_hazards_tiled/data.yaml
python -m field_workbench train --task facility_building --data data/datasets/facility_building/data.yaml
python -m field_workbench train --task facility_condition --data data/datasets/facility_condition
```
`overview_fire_binary`는 비교 실험용이며 자동 배포 대상이 아닙니다.

학습과 분리된 test split 평가 결과를 저장하려면:

```powershell
python -m field_workbench model-val `
  --task facility_condition `
  --data data/datasets/facility_condition `
  --split test `
  --out runs/facility_condition_test
```

학습을 시작하지 않고 경로와 클래스 계약만 확인하려면 `--dry-run`을 붙입니다.
배포 가중치는 각각 `models/<task>/best.pt`에 저장됩니다.

## 4. 모델 정량 및 직접 추론

```powershell
python -m field_workbench model-val --config configs/venue.yaml --task overview_fire --data data/datasets/overview_fire
python -m field_workbench model-val --config configs/venue.yaml --task low_alt_hazards --data data/datasets/low_alt_hazards_tiled/data.yaml

python -m field_workbench model-check --config configs/venue.yaml --task overview_fire --images data/venue_validation/overview
python -m field_workbench model-check --config configs/venue.yaml --task low_alt_hazards --images data/venue_validation/low_alt_hazards
```

추론 전략은 다음과 같습니다.

```text
overview_fire + overview_damage: shared_bev_facility_roi_batch_classification
overview_fire: bev_facility_roi_batch_classification
low_alt_hazards: sahi
facility_building: full_frame_building_detection
facility_condition: classification_crop
facility_closeup: building_detect_center_nearest_crop_classify
```

`facility_building model-val`은 운영 `predict`와 같은 단일 이미지 최소 직사각형
padding으로 측정합니다. 다른 `model-val`은 base YOLO 지표를 측정하고 `model-check`는
mission과 같은 6-crop classification, SAHI 또는 full-frame 경로를 시각적으로 검증합니다.
`overview-fire-infer`는 BEV와 6개 crop을 한 번 만든 뒤 화재와 overview 파손 모델의
구역별 확률 및 결합 상태를 함께 기록합니다.

## 5. ArUco/BEV와 저고도 정합

```powershell
python -m field_workbench overview-check `
  --config configs/venue.yaml `
  --image data/venue_validation/overview/overview_01.jpg

python -m field_workbench registration-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_hazards/low_01.jpg
```

ArUco ID/모서리와 BEV를 확인한 뒤 SIFT inlier, reprojection error, 저고도 footprint와
중심 zone을 확인합니다.

`overview-check`는 운영 설정과 동일하게 네 마커 중심의 바깥 방향 모서리를 MAP의
좌상단·우상단·우하단·좌하단 경계에 대응시킵니다. 결과 이미지에서 마커 중심이 아니라
마커 외곽 끝까지 BEV에 포함되는지 확인해야 합니다.
같은 `--out` 경로를 다시 사용하면 이전 overview-check 이미지, `result.json`, `bev/`
산출물을 먼저 지우고 현재 실행 결과만 저장합니다. 또한 메인 pipeline의
`OverviewFireClassifier`와 동일한 cropper로 `FA-01~FA-06` 입력을 만들고
`06_facility_rois.jpg`, `07_facility_crops.jpg`, `facility_crops/FA-*.jpg`로 저장합니다.

## 6. 저고도 UXO/폭파구 좌표 확인

```powershell
python -m field_workbench low-alt-hazards-map-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --low-alt data/venue_validation/low_alt_hazards/low_01.jpg
```

한 번의 통합 SAHI 추론 결과가 동일한 homography로 world 좌표와 RW/TW zone에
매핑되는지 확인합니다. RW/TW 밖 탐지는 `accepted: false`로 기록됩니다.

## 7. 라우팅 순서 확인

```powershell
Copy-Item field_workbench/examples/routing_manifest.yaml field_workbench/routing_manifest.local.yaml
python -m field_workbench routing-check `
  --config configs/venue.yaml `
  --overview data/venue_validation/overview/overview_01.jpg `
  --manifest field_workbench/routing_manifest.local.yaml
```

예상 route는 `overview`, `facility_position`, `facility_closeup`,
`low_alt_hazards`, `ignored_geo_failure`, `ignored_outside`입니다.
