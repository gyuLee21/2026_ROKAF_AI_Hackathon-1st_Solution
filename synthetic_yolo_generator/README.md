# 독립형 합성 YOLO26 데이터 생성기

이 폴더는 사용자가 준비한 RGBA PNG 누끼와 배경을 합성합니다. 고고도 화재 task는
BEV 장면과 `fire_zones` manifest를 만들고, 저고도 hazard task는 YOLO Object Detection
이미지/라벨과 `data.yaml`을 만듭니다. 운영 파이프라인과 분리되어 있으며 Copy-Paste는
실제 촬영 데이터의 보조 증강 용도입니다.

생성 task는 다음 두 개입니다.

- `generate_overview_fire.py`: 고고도 BEV 화재 장면과 zone manifest
- `generate_low_alt_hazards.py`: 저고도 UXO 3종과 폭파구 3종 통합 6클래스

시설 외벽의 `normal/damage` classification 데이터는 만들지 않습니다.

## 1. 설치

저장소 루트에서 실행합니다.

```powershell
python -m pip install -r synthetic_yolo_generator\requirements.txt
```

## 2. 누끼 준비

각 누끼는 실제 alpha channel이 있는 RGBA PNG여야 합니다. 클래스마다 최소 3개가
필요하고 5개 이상을 권장합니다. 저고도 폭파구는 고고도 자산을 재사용하지 말고
실제 저고도 시점과 해상도로 별도 촬영한 자산을 사용합니다.

```text
datasets/source/overview_fire/cutouts/
└── fire/

datasets/source/low_alt_hazards/cutouts/
├── cluster/
├── dumb/
├── missile/
├── crater_small/
├── crater_medium/
└── crater_big/
```

## 3. 배경과 배치 영역 준비

### Overview fire

고고도 top-view 또는 표준 BEV 배경을 아래에 넣습니다.

```text
datasets/source/overview_fire/backgrounds/
```

화재는 FA-01~FA-06 고정 위치에만 배치됩니다. 생성기는 화재가 있는 장면과 빈
negative 장면을 균형 있게 만듭니다. 고고도 데이터에는 폭파구를 합성하거나
라벨링하지 않습니다.

### Low-alt hazards

저고도 RW/TW 배경을 아래에 넣습니다.

```text
datasets/source/low_alt_hazards/backgrounds/
```

배경이 이미 활주로/유도로만 crop된 이미지라면 전체 영역 배치를 사용할 수 있습니다.
그 외에는 배경과 같은 stem의 흑백 PNG mask를 추가합니다.

```text
backgrounds/low_01.png
masks/low_01.png
```

흰색은 배치 허용 RW/TW, 검은색은 금지 영역입니다. mask 크기는 배경과 같아야
합니다. 생성기는 `empty`, `uxo_only`, `crater_only`, `mixed` 장면을 균형 있게
생성하며 모든 이미지에 여섯 클래스를 강제로 넣지 않습니다.

## 4. 입력 검사와 생성

```powershell
cd synthetic_yolo_generator

python generate_overview_fire.py --preflight-only
python generate_low_alt_hazards.py --preflight-only

python generate_overview_fire.py
python generate_low_alt_hazards.py
```

누끼 수, alpha channel, 배경/mask 크기, 클래스 순서가 잘못되면 생성 전에
중단합니다. 출력은 다음 위치에 저장됩니다.

```text
datasets/scenes/overview_fire/
datasets/yolo26/low_alt_hazards/
```

고고도 출력은 classification dataset의 중간 장면입니다.

```text
datasets/scenes/overview_fire/
├── scene_manifest.json
├── scenes/{train,val}/*.png
├── metadata/{train,val}/*.json
├── previews/{train,val}/*_preview.png
└── rejected/*.json
```

저고도 출력은 YOLO detection 구조입니다.

```text
├── data.yaml
├── dataset_manifest.json
├── images/{train,val}/*.png
├── labels/{train,val}/*.txt
├── metadata/{train,val}/*.json
├── previews/{train,val}/*_preview.png
└── rejected/*.json
```

동일 원본 배경에서 파생된 합성 이미지는 모두 같은 split에 배치되어 train/val
배경 누출을 방지합니다.

고고도 장면은 저장소 루트에서 공통 crop 준비 도구로 변환합니다.

```powershell
python -m bda_pipeline.app.prepare_overview_fire_crops `
  --manifest synthetic_yolo_generator/datasets/scenes/overview_fire/scene_manifest.json `
  --out data/datasets/overview_fire `
  --config configs/venue.yaml
```

결과는 `train/{fire,non_fire}`, `val/{fire,non_fire}`, `crop_manifest.json`이며,
같은 background의 여섯 crop은 항상 같은 split에 들어갑니다.

## 5. YOLO26 클래스 순서

`overview_fire` classification ImageFolder 순서:

```text
0 fire
1 non_fire
```

`low_alt_hazards`:

```text
0 cluster
1 dumb
2 missile
3 crater_small
4 crater_medium
5 crater_big
```

저고도 TXT 각 줄은 `class_id x_center y_center width height` 형식이며 좌표는 0~1로
정규화됩니다. bbox는 resize 후 `alpha >= 8`인 실제 객체 픽셀로 계산합니다.

## 6. 화질과 검증 원칙

- 배경 해상도와 합성되지 않은 RGB 픽셀은 변경하지 않습니다.
- 누끼만 premultiplied-alpha Lanczos 방식으로 조절합니다.
- 학습 이미지는 무손실 PNG로 저장하고 round-trip 픽셀 검사를 수행합니다.
- preview는 학습 이미지 폴더와 분리합니다.
- 실제 저고도 폭파구와 실제 화재 사진은 validation에 반드시 포함합니다.

대량 생성 전 각 config의 작은 기본 생성량으로 preview와 metadata를 확인한 후
`generation.image_count`를 원하는 수량으로 변경하십시오. 기존 출력 이미지가 있으면
안전을 위해 덮어쓰지 않고 중단합니다.
