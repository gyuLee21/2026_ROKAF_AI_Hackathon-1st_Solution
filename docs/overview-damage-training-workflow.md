# Overview Damage Classification

The overview damage model is independent from the close-up `facility_condition`
model. It classifies the same six deterministic BEV facility crops used by
`overview_fire`, so homography, BEV warping, and cropping run once per overview.

## Label And Finalize

```powershell
python -m field_workbench overview-damage-prepare
data\labeling\overview_damage_20260714\label_with_xanylabeling.bat
python -m field_workbench overview-damage-finalize --overwrite
```

Select exactly one image flag, `damage` or `normal`, for every crop. The
finalizer verifies every PNG/JSON pair listed by the current workspace manifest,
including image dimensions, hashes, and flags.
It splits by source overview image at 80:20, preventing crops from one source
image from appearing in both train and validation.

## Train And Validate

```powershell
python -m field_workbench train --task overview_damage
python -m field_workbench model-val --task overview_damage --data data\datasets\overview_damage
```

The trained weight is deployed to `models/overview_damage/best.pt`. Validation
writes accuracy, a confusion matrix, per-class precision/recall/F1, and a list
of misclassified images under `runs/field_workbench`.

## Runtime Policy

The runtime performs one overview registration and one six-zone crop pass. It
runs `overview_fire` and `overview_damage` on that shared crop batch and merges
accepted states using `fire > destroy > normal`. A damage result below its 0.70
class threshold does not update that zone. On a first observation, the accepted
fire result still provides the temporary `normal` state for that zone.

The standalone `overview-fire-infer` command now reports both model outputs,
the combined state, and separate fire/damage batch timings for each image.
