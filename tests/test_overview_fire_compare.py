from collections import Counter

import numpy as np
import pytest

from field_workbench.import_overview_inference_labels import _parse_label_overrides
from field_workbench.overview_fire_compare import (
    SPLIT_TARGETS,
    _validate_dataset_records,
    apply_augmentation,
    checkpoint_rank,
)


def test_label_override_parser_validates_zone_and_class():
    assert _parse_label_overrides(
        ["FA-01=fire2", "fa-04=fire1"], {"fire1", "fire2", "nonfire"}
    ) == {"FA-01": "fire2", "FA-04": "fire1"}

    with pytest.raises(ValueError, match="unsupported label override"):
        _parse_label_overrides(["FA-01=damage"], {"fire1", "fire2", "nonfire"})


def test_augmentation_preserves_shape_and_records_d4_and_photometric_parameters():
    image = np.full((80, 80, 3), 180, dtype=np.uint8)
    augmented, metadata = apply_augmentation(image, index=1, seed=42)

    assert augmented.shape == image.shape
    assert metadata["rotation_degrees"] == 180
    assert 0.60 <= metadata["brightness"] <= 1.50
    assert 0.80 <= metadata["contrast"] <= 1.20
    assert 0.10 <= metadata["occlusion_fraction"] <= 0.25
    assert not np.array_equal(augmented, image)


def test_split_validation_requires_exact_ratio_and_no_parent_leakage():
    records = []
    for split, targets in SPLIT_TARGETS.items():
        for label, count in targets.items():
            for index in range(count):
                records.append(
                    {
                        "label": label,
                        "split": split,
                        "augmentation_group_id": f"{split}_{label}_{index}",
                        "is_augmented": True,
                        "transform": {"rotation_degrees": 90 if index % 2 == 0 else 180},
                    }
                )

    _validate_dataset_records(records)
    assert Counter(item["label"] for item in records if item["split"] == "train") == Counter(
        SPLIT_TARGETS["train"]
    )

    records[-1]["augmentation_group_id"] = records[0]["augmentation_group_id"]
    with pytest.raises(ValueError, match="leaked across splits"):
        _validate_dataset_records(records)


def test_checkpoint_rank_breaks_top1_ties_by_fire_metrics_then_val_loss():
    baseline = checkpoint_rank(
        top1_accuracy=0.95,
        fire_recall=0.80,
        fire_f1=0.84,
        val_loss=0.20,
    )
    better_recall = checkpoint_rank(
        top1_accuracy=0.95,
        fire_recall=0.90,
        fire_f1=0.82,
        val_loss=0.30,
    )
    better_f1 = checkpoint_rank(
        top1_accuracy=0.95,
        fire_recall=0.80,
        fire_f1=0.90,
        val_loss=0.30,
    )
    lower_loss = checkpoint_rank(
        top1_accuracy=0.95,
        fire_recall=0.80,
        fire_f1=0.84,
        val_loss=0.10,
    )

    assert better_recall > baseline
    assert better_f1 > baseline
    assert lower_loss > baseline

    higher_top1 = checkpoint_rank(
        top1_accuracy=0.96,
        fire_recall=0.10,
        fire_f1=0.10,
        val_loss=1.00,
    )
    assert higher_top1 > better_recall
