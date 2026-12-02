# Synthetic YOLO26 data generator

A standalone tool that composites RGBA PNG cut-outs onto backgrounds. The high-altitude fire task produces BEV scenes with a
`fire_zones` manifest; the low-altitude hazard task produces YOLO detection images, labels and `data.yaml`. It is separate from
the mission pipeline, and copy-paste data is only an auxiliary augmentation to real photos.

| Script | Output |
|---|---|
| `generate_overview_fire.py` | High-altitude BEV fire scenes and a zone manifest |
| `generate_low_alt_hazards.py` | Low-altitude scenes with 3 UXO and 3 crater classes (6 classes) |

No `normal/damage` facility classification data is generated.

## 1. Installation

From the repository root:

```powershell
python -m pip install -r synthetic_yolo_generator\requirements.txt
```

## 2. Cut-outs

Every cut-out must be an RGBA PNG with a real alpha channel; at least 3 per class are required and 5 or more are recommended.
Low-altitude craters must come from photos taken at low altitude and resolution, not reused high-altitude assets.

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

## 3. Backgrounds and placement areas

### Overview fire

Put high-altitude top views or standard BEV backgrounds in `datasets/source/overview_fire/backgrounds/`.
Fire is placed only at the fixed FA-01…FA-06 positions, and the generator balances scenes with fire and empty negatives.
No craters are composited or labeled in high-altitude data.

### Low-altitude hazards

Put low-altitude RW/TW backgrounds in `datasets/source/low_alt_hazards/backgrounds/`. If a background is already cropped to
runway/taxiway the whole area can be used; otherwise add a black-and-white PNG mask with the same stem and size:

```text
backgrounds/low_01.png
masks/low_01.png
```

White marks allowed RW/TW areas and black forbidden ones. The generator balances `empty`, `uxo_only`, `crater_only` and `mixed`
scenes instead of forcing all six classes into every image.

## 4. Preflight and generation

```powershell
cd synthetic_yolo_generator

python generate_overview_fire.py --preflight-only
python generate_low_alt_hazards.py --preflight-only

python generate_overview_fire.py
python generate_low_alt_hazards.py
```

Generation stops beforehand if cut-out counts, alpha channels, background/mask sizes or class order are wrong.
High-altitude output is an intermediate scene set for classification:

```text
datasets/scenes/overview_fire/
├── scene_manifest.json
├── scenes/{train,val}/*.png
├── metadata/{train,val}/*.json
├── previews/{train,val}/*_preview.png
└── rejected/*.json
```

Low-altitude output uses the YOLO detection layout:

```text
datasets/yolo26/low_alt_hazards/
├── data.yaml
├── dataset_manifest.json
├── images/{train,val}/*.png
├── labels/{train,val}/*.txt
├── metadata/{train,val}/*.json
├── previews/{train,val}/*_preview.png
└── rejected/*.json
```

All images derived from the same background go to the same split to prevent train/val leakage.
High-altitude scenes are converted with the shared crop tool from the repository root:

```powershell
python -m bda_pipeline.app.prepare_overview_fire_crops `
  --manifest synthetic_yolo_generator/datasets/scenes/overview_fire/scene_manifest.json `
  --out data/datasets/overview_fire `
  --config configs/venue.yaml
```

The result is `train/{fire,non_fire}`, `val/{fire,non_fire}` and `crop_manifest.json`; the six crops of one background always
share a split.

## 5. Class order

`overview_fire` (classification, ImageFolder order): `0 fire`, `1 non_fire`

`low_alt_hazards`: `0 cluster`, `1 dumb`, `2 missile`, `3 crater_small`, `4 crater_medium`, `5 crater_big`

Each label line is `class_id x_center y_center width height`, normalized to 0–1. Boxes are computed after resizing from the
object pixels with `alpha >= 8`.

## 6. Image quality and validation

- Background resolution and non-composited RGB pixels are never changed.
- Only cut-outs are resized, with premultiplied-alpha Lanczos.
- Training images are saved as lossless PNG and verified with a round-trip pixel check.
- Previews are kept out of the training image folders.
- Real low-altitude craters and real fire photos must be part of validation.

Check previews and metadata with the small default count in each config before setting `generation.image_count` to the desired
number. Generation stops instead of overwriting existing output images.
