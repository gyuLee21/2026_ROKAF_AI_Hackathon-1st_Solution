import json
from pathlib import Path

import cv2
import numpy as np

from bda_pipeline.app.prepare_facility_condition_dataset import (
    prepare_facility_condition_dataset,
)


def _write_import(root: Path, count_per_class: int = 20) -> None:
    for class_index, class_name in enumerate(("damage", "normal")):
        for index in range(count_per_class):
            path = root / "train" / class_name / f"{class_name}_{index:03d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image = np.full((24, 32, 3), class_index * 100 + index, dtype=np.uint8)
            assert cv2.imwrite(str(path), image)


def test_prepare_facility_condition_dataset_replaces_old_and_stratifies(tmp_path: Path):
    source = tmp_path / "labeled"
    output = tmp_path / "facility_condition"
    _write_import(source)
    output.mkdir()
    (output / "old.cache").write_text("old", encoding="utf-8")

    manifest_path = prepare_facility_condition_dataset(source, output, replace=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["image_count"] == 40
    assert manifest["class_counts"] == {"damage": 20, "normal": 20}
    assert manifest["split_counts"] == {
        "train": {"damage": 14, "normal": 14},
        "val": {"damage": 3, "normal": 3},
        "test": {"damage": 3, "normal": 3},
    }
    assert not (output / "old.cache").exists()
    assert len(list(output.rglob("*.png"))) == 40
    hashes = [record["sha256"] for record in manifest["records"]]
    assert len(hashes) == len(set(hashes))


def test_prepare_facility_condition_dataset_is_reproducible(tmp_path: Path):
    source = tmp_path / "labeled"
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_import(source)

    first_manifest = prepare_facility_condition_dataset(source, first, seed=17)
    second_manifest = prepare_facility_condition_dataset(source, second, seed=17)

    def assignments(path: Path) -> list[tuple[str, str, str]]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return sorted(
            (Path(record["source"]).name, record["class_name"], record["split"])
            for record in payload["records"]
        )

    assert assignments(first_manifest) == assignments(second_manifest)
