import hashlib
import json

import numpy as np
import pytest

from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import save_image
from field_workbench.overview_damage_dataset import finalize_workspace, read_xany_label


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_damage_label_requires_matching_image_metadata(tmp_path):
    image = tmp_path / "crop.png"
    assert save_image(image, np.zeros((8, 12, 3), dtype=np.uint8))
    annotation = image.with_suffix(".json")
    annotation.write_text(json.dumps({
        "imagePath": image.name, "imageWidth": 12, "imageHeight": 8,
        "flags": {"damage": True, "normal": False},
    }), encoding="utf-8")
    assert read_xany_label(annotation, image) == "damage"
    payload = json.loads(annotation.read_text(encoding="utf-8"))
    payload["imageWidth"] = 11
    annotation.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dimensions mismatch"):
        read_xany_label(annotation, image)


def test_damage_finalize_groups_source_images(tmp_path):
    workspace = tmp_path / "workspace"
    records = []
    for group_index in range(4):
        for zone_index, label in enumerate(("damage", "normal"), start=1):
            name = f"source_{group_index}__FA-0{zone_index}.png"
            image = workspace / "xanylabeling" / name
            assert save_image(image, np.full((8, 12, 3), group_index * 20 + zone_index, dtype=np.uint8))
            image.with_suffix(".json").write_text(json.dumps({
                "imagePath": name, "imageWidth": 12, "imageHeight": 8,
                "flags": {"damage": label == "damage", "normal": label == "normal"},
            }), encoding="utf-8")
            records.append({
                "group_id": f"source_{group_index}", "zone": f"FA-0{zone_index}",
                "crop": f"xanylabeling/{name}", "sha256": _digest(image),
            })
    atomic_write_json(workspace / "workspace_manifest.json", {"records": records})
    result = finalize_workspace(workspace, tmp_path / "dataset", val_fraction=0.25)
    payload = json.loads(result.read_text(encoding="utf-8"))
    assert payload["class_counts"] == {
        "train": {"damage": 3, "normal": 3},
        "val": {"damage": 1, "normal": 1},
    }
    grouped = {}
    for record in payload["records"]:
        grouped.setdefault(record["group_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in grouped.values())
