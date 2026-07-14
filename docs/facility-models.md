# 시설 모델 데이터셋 및 배포 현황

기준 일자: 2026-07-15

이 문서는 현재 임무 파이프라인이 사용하는 시설 모델 2종의 학습 데이터, 학습 설정, 검증 결과와 배포 weight를 기록한다. `facility_building`은 bbox detection이고 `facility_condition`은 선택된 building crop 전체를 `damage/normal`로 분류하는 classification이다.

## 저장 정책

```text
data/labeling/dataset3_damage_only/
├─ incoming/                       # 새 근접 원본 임시 투입
├─ source_closeups/                # crop을 만든 추가 근접 원본
└─ labeled/
   ├─ damage/                      # 사람이 확정한 분류 원본
   └─ normal/

data/datasets/
├─ facility_building/              # YOLO detection train/valid/test
└─ facility_condition/             # YOLO classification train/val/test

models/
├─ facility_building/best.pt       # 운영 building detector
└─ facility_condition/best.pt      # 운영 damage/normal classifier
```

- 대용량 이미지, ZIP, Ultralytics cache와 `runs/`는 Git에 포함하지 않는다.
- `facility_building/data.yaml`과 각 dataset manifest는 상대경로와 통계 확인용으로 Git에 포함한다.
- 운영에 필요한 두 `best.pt`는 Git에 포함한다.
- 두 weight의 경로와 checksum은 `models/model_manifest.json`에서도 확인한다.
- 데이터셋을 교체할 때는 기존 폴더에 파일을 섞지 않고 준비 도구의 원자적 `--replace`를 사용한다.

## Facility building detector

| 항목 | 값 |
|---|---|
| 작업 | YOLO detection |
| 클래스 | `0: building` |
| 데이터 경로 | `data/datasets/facility_building/data.yaml` |
| 이미지 | 270장 |
| bbox | 1,053개 |
| 분할 | train 197장/773 bbox, valid 34장/128 bbox, test 39장/152 bbox |
| 기반 모델 | `models/pretrained/yolo26n.pt` |
| 학습 | imgsz 640, batch 8, workers 4, seed 42, 최대 100 epochs, patience 20 |
| 완료 | 95 epochs에서 EarlyStopping |
| 최고 validation | epoch 75, precision 0.91993, recall 0.94531, mAP50 0.97218, mAP50-95 0.84325 |
| 최종 weight | `models/facility_building/best.pt` |
| SHA-256 | `35eaf3582e43986f162633ef4b845ade9f1f33675055219bc278e5dae243d3f3` |

실제 임무에서는 full-frame으로 building을 검출한 뒤 이미지 중앙을 포함하는 bbox를 우선한다. 중앙을 포함하는 bbox가 없으면 bbox 영역이 이미지 중앙에 가장 가까운 후보 하나를 선택한다.

학습 명령:

```powershell
python -m field_workbench train `
  --task facility_building `
  --data data/datasets/facility_building/data.yaml `
  --epochs 100 `
  --out runs/facility_building_100epochs
```

## Facility condition classifier

| 항목 | 값 |
|---|---|
| 작업 | YOLO classification |
| 클래스 | `0: damage`, `1: normal` |
| 확정 라벨 원본 | `data/labeling/dataset3_damage_only/labeled/{damage,normal}` |
| 학습 데이터 | `data/datasets/facility_condition` |
| 전체 이미지 | 291장 (`damage` 159, `normal` 132) |
| train | 203장 (`damage` 111, `normal` 92) |
| val | 44장 (`damage` 24, `normal` 20) |
| test | 44장 (`damage` 24, `normal` 20) |
| 분할 | 클래스 층화 무작위 70/15/15, seed 42 |
| 기반 모델 | `models/pretrained/yolo26n-cls.pt` |
| 학습 | imgsz 512, batch 16, workers 4, seed 42, 최대 200 epochs, patience 20 |
| 완료 | 24 epochs에서 EarlyStopping |
| test | Top-1 1.000, damage 24/24, normal 20/20 |
| 최종 weight | `models/facility_condition/best.pt` |
| SHA-256 | `5a2fdbfa18a2d7655b161514e8dde8f7a9abf984918d6adc4f0fd4b2163cfcbd` |

292개 crop 중 사람이 의도적으로 제외한 1장은 학습 데이터에 넣지 않았다. 현재 split은 사용자의 요청에 따라 이미지 단위 무작위 분할이므로 같은 영상의 인접 프레임이 서로 다른 split에 존재할 수 있다. test 100%는 이 데이터 분포의 결과이며, 새로운 촬영 영상에 대한 별도 현장 검증을 일반화 성능 기준으로 사용해야 한다.

데이터셋 재생성:

```powershell
python -m bda_pipeline.app.prepare_facility_condition_dataset `
  --source data/labeling/dataset3_damage_only/labeled `
  --out data/datasets/facility_condition `
  --seed 42 `
  --replace
```

학습:

```powershell
python -m field_workbench train `
  --task facility_condition `
  --data data/datasets/facility_condition `
  --epochs 200 `
  --patience 20 `
  --out runs/facility_condition_train
```

독립 test 평가:

```powershell
python -m field_workbench model-val `
  --task facility_condition `
  --data data/datasets/facility_condition `
  --split test `
  --out runs/facility_condition_test
```

평가 결과는 `runs/facility_condition_test/result.json`과 `runs/facility_condition_test/ultralytics_test/`에 저장된다.
