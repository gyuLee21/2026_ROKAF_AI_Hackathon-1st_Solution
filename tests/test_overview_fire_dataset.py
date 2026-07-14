import json
from pathlib import Path

import numpy as np
import pytest

from bda_pipeline.io.json_store import atomic_write_json
from bda_pipeline.vision.preprocess import save_image
from field_workbench.overview_fire_dataset import finalize_workspace, read_xany_label


def test_read_xany_label_requires_exactly_one_class(tmp_path):
    annotation = tmp_path / "crop.json"
    annotation.write_text(
        json.dumps({"flags": {"fire1": True, "fire2": False, "nonfire": False}}),
        encoding="utf-8",
    )

    assert read_xany_label(annotation) == "fire1"

    annotation.write_text(
        json.dumps({"flags": {"fire1": True, "fire2": True, "nonfire": False}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="select exactly one"):
        read_xany_label(annotation)


def test_finalize_workspace_splits_by_source_group(tmp_path):
    workspace = tmp_path / "workspace"
    crops = workspace / "xanylabeling"
    records = []
    for group_index in range(4):
        group_id = f"source_{group_index}"
        for zone_index, label in enumerate(("fire1", "fire2", "nonfire"), start=1):
            name = f"{group_id}__FA-0{zone_index}.png"
            crop_path = crops / name
            image = np.full(
                (10, 12, 3),
                group_index * 30 + zone_index,
                dtype=np.uint8,
            )
            assert save_image(crop_path, image)
            crop_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "flags": {
                            "fire1": label == "fire1",
                            "fire2": label == "fire2",
                            "nonfire": label == "nonfire",
                        }
                    }
                ),
                encoding="utf-8",
            )
            records.append(
                {
                    "source": f"raw/{group_id}.jpg",
                    "group_id": group_id,
                    "zone": f"FA-0{zone_index}",
                    "crop": f"xanylabeling/{name}",
                }
            )
    atomic_write_json(workspace / "workspace_manifest.json", {"records": records})

    manifest_path = finalize_workspace(
        workspace,
        tmp_path / "dataset",
        val_fraction=0.25,
        seed=42,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["crop_count"] == 12
    assert manifest["class_counts"]["train"] == {
        "fire1": 3,
        "fire2": 3,
        "nonfire": 3,
    }
    assert manifest["class_counts"]["val"] == {
        "fire1": 1,
        "fire2": 1,
        "nonfire": 1,
    }
    record_splits = {}
    for record in manifest["records"]:
        record_splits.setdefault(record["group_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in record_splits.values())


def test_finalize_workspace_reports_missing_annotations(tmp_path):
    workspace = tmp_path / "workspace"
    crop = workspace / "xanylabeling" / "missing.png"
    assert save_image(crop, np.zeros((8, 8, 3), dtype=np.uint8))
    atomic_write_json(
        workspace / "workspace_manifest.json",
        {"records": [{"group_id": "source", "crop": "xanylabeling/missing.png"}]},
    )

    with pytest.raises(ValueError, match="annotations are incomplete"):
        finalize_workspace(workspace, tmp_path / "dataset")
