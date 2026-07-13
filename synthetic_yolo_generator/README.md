# 독립형 합성 YOLO26 데이터 생성기

이 폴더는 기존 `bda_pipeline`을 import하거나 수정하지 않습니다. 사용자가 준비한
RGBA PNG 누끼와 배경 이미지를 합성하고, 합성 결과와 같은 이름의 YOLO Object
Detection TXT 라벨, `data.yaml`, 검수용 preview, JSON metadata를 생성합니다.

기본 설정은 실제 데이터 투입 전 검수용으로 **각 프로그램당 총 5장**입니다.

- `generate_overview_damage.py`: train 4장 + val 1장
- `generate_low_alt_uxo.py`: train 4장 + val 1장

이 도구의 `overview_damage`는 `crater_small/crater_medium/crater_big/fire`만 뜻합니다. 시설 외벽의 `normal/damage` classification 데이터나 건물 파손 paste 이미지는 생성하지 않습니다. 시설 상태 데이터는 실제 building detector crop을 사람이 분류하는 2단계 흐름으로 준비합니다.

## 1. 설치

저장소 루트에서 현재 Python 환경에 독립 생성기 의존성을 설치합니다.

```powershell
python -m pip install -r synthetic_yolo_generator\requirements.txt
```

## 2. 누끼 준비

모든 누끼는 실제 alpha channel이 있는 RGBA PNG여야 합니다. 클래스별 최소 3개가
필요하며 5개를 권장합니다. 투명 여백은 실행 중 alpha 기준으로 자동 제거하지만
원본 누끼 파일 자체는 변경하지 않습니다.

```text
datasets/source/overview_damage/cutouts/
├── fire/
├── crater_small/
├── crater_medium/
└── crater_big/

datasets/source/low_alt_uxo/cutouts/
├── cluster/
├── dumb/
└── missile/
```

같은 폴더의 여러 PNG는 서로 다른 외형이지만 동일한 YOLO class ID를 사용합니다.
한 이미지 안에서는 가능한 한 서로 다른 누끼를 사용하고, 전체 생성량에서는
누끼별 사용 횟수를 균등하게 맞춥니다.

## 3. 배경 준비

지원 입력 형식은 PNG, JPG, JPEG입니다. 합성 출력은 입력 형식과 관계없이 무손실
RGB PNG입니다.

### Overview damage

고고도 top-view 또는 표준 BEV 배경을 아래에 넣습니다.

```text
datasets/source/overview_damage/backgrounds/
```

기본 좌표는 현재 경기장 배치를 정규화한 값입니다.

- 화재: FA-01~FA-06 중심점
- 폭파구: 화면 세로 20%~80%의 RW/TW 합집합

따라서 원근이 남은 일반 사선 사진이 아니라 경기장에 정렬된 top-view/BEV 배경을
사용해야 합니다. 배경마다 정확한 허용 영역이 다르면 배경과 같은 stem의 흑백 PNG
mask를 다음 폴더에 넣습니다.

```text
backgrounds/overview_01.png
masks/overview_01.png
```

mask에서 흰색은 폭파구 배치 허용, 검은색은 금지입니다. mask 크기는 배경과 정확히
같아야 합니다.

### Low-alt UXO

저고도 원본 배경은 아래에 넣습니다.

```text
datasets/source/low_alt_uxo/backgrounds/
```

기본 설정은 이미지 전체에 UXO를 배치합니다. 활주로/유도로 표면에만 배치하려면
같은 stem의 mask를 `datasets/source/low_alt_uxo/masks/`에 추가합니다.

## 4. 입력 검사

```powershell
cd synthetic_yolo_generator

python generate_overview_damage.py --preflight-only
python generate_low_alt_uxo.py --preflight-only
```

누끼가 3개 미만이거나 alpha channel이 없거나 배경/mask 크기가 다르면 생성 전에
오류로 중단합니다.

## 5. 5장 시험 생성

```powershell
python generate_overview_damage.py
python generate_low_alt_uxo.py
```

결과는 모두 이 독립 폴더 아래에 저장됩니다.

```text
datasets/yolo26/overview_damage/
├── data.yaml
├── dataset_manifest.json
├── images/train/*.png
├── images/val/*.png
├── labels/train/*.txt
├── labels/val/*.txt
├── metadata/train/*.json
├── metadata/val/*.json
├── previews/train/*_preview.png
├── previews/val/*_preview.png
└── rejected/*.json
```

UXO 결과는 `datasets/yolo26/uxo/`에 같은 구조로 생성됩니다.

## 6. YOLO26 클래스 순서

Overview damage:

```text
0 crater_small
1 crater_medium
2 crater_big
3 fire
```

UXO:

```text
0 cluster
1 dumb
2 missile
```

각 TXT 줄은 다음 Ultralytics YOLO 형식입니다.

```text
class_id x_center y_center width height
```

좌표는 0~1 정규화 값이고 소수점 8자리로 저장합니다. bbox는 resize 이후 실제 alpha
mask에서 `alpha >= 8`인 픽셀만 사용합니다.

## 7. 화질 보존

- 배경 해상도와 배경 RGB 픽셀은 재샘플링하지 않습니다.
- 객체가 합성되지 않은 모든 픽셀은 원본 디코딩 픽셀과 같은지 검사합니다.
- 누끼만 premultiplied-alpha Lanczos 방식으로 0.9~1.1배 조절합니다.
- 학습 이미지는 PNG, `compress_level=0`, `optimize=false`로 저장합니다.
- 저장 후 PNG를 다시 열어 모든 픽셀이 같은지 round-trip 검사합니다.
- preview는 별도 파일이며 학습 이미지 폴더에 들어가지 않습니다.

## 8. 1,000장으로 변경

5장 preview와 metadata를 확인한 후 각 config에서 다음 값만 변경합니다.

```yaml
generation:
  image_count: 1000
```

기존 출력 폴더에 이미지가 있으면 안전을 위해 덮어쓰지 않고 중단합니다. 이전 5장
시험 결과를 다른 곳으로 옮기거나 출력 폴더를 비운 뒤 다시 실행해야 합니다.
