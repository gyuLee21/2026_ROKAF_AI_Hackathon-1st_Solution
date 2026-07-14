import numpy as np
import pytest

from bda_pipeline.core.event_models import RawDetection
from bda_pipeline.detectors.facility_crop import (
    crop_image_by_bbox,
    expand_bbox_with_margin,
    make_center_crop_bbox,
    pad_image_to_square,
    select_building_bboxes_for_condition_dataset,
    select_center_nearest_building_bbox,
    select_largest_building_bbox,
)


def test_largest_visible_bbox_wins_even_when_it_is_off_center():
    detections = [
        RawDetection("building", 0.99, (40.0, 40.0, 60.0, 60.0)),
        RawDetection("building", 0.70, (0.0, 5.0, 50.0, 80.0)),
    ]

    selected = select_largest_building_bbox(detections, 100, 100)

    assert selected is not None
    assert selected[0] is detections[1]
    assert selected[1] == (0.0, 5.0, 50.0, 80.0)


def test_bbox_tie_uses_confidence_then_original_order():
    detections = [
        RawDetection("building", 0.80, (0.0, 0.0, 20.0, 20.0)),
        RawDetection("building", 0.90, (30.0, 30.0, 50.0, 50.0)),
        RawDetection("building", 0.90, (60.0, 60.0, 80.0, 80.0)),
    ]

    selected = select_largest_building_bbox(detections, 100, 100)

    assert selected is not None
    assert selected[0] is detections[1]


def test_center_containing_bbox_wins_over_larger_off_center_bbox():
    detections = [
        RawDetection("building", 0.70, (40.0, 40.0, 60.0, 60.0)),
        RawDetection("building", 0.99, (0.0, 0.0, 35.0, 95.0)),
    ]

    selected = select_center_nearest_building_bbox(detections, 100, 100)

    assert selected is not None
    assert selected[0] is detections[0]
    assert selected[1] == (40.0, 40.0, 60.0, 60.0)


def test_nearest_bbox_area_wins_when_no_bbox_contains_image_center():
    detections = [
        RawDetection("building", 0.99, (0.0, 0.0, 20.0, 20.0)),
        RawDetection("building", 0.70, (60.0, 45.0, 80.0, 65.0)),
    ]

    selected = select_center_nearest_building_bbox(detections, 100, 100)

    assert selected is not None
    assert selected[0] is detections[1]


def test_center_selection_tie_uses_confidence_then_area_then_order():
    detections = [
        RawDetection("building", 0.80, (40.0, 40.0, 60.0, 60.0)),
        RawDetection("building", 0.90, (45.0, 45.0, 55.0, 55.0)),
        RawDetection("building", 0.90, (45.0, 45.0, 55.0, 55.0)),
    ]

    selected = select_center_nearest_building_bbox(detections, 100, 100)

    assert selected is not None
    assert selected[0] is detections[1]


def test_condition_dataset_selects_largest_plus_best_high_confidence_box():
    detections = [
        RawDetection("building", 0.80, (0.0, 0.0, 80.0, 80.0)),
        RawDetection("building", 0.96, (10.0, 10.0, 30.0, 30.0)),
        RawDetection("building", 0.99, (40.0, 40.0, 60.0, 60.0)),
    ]

    selected = select_building_bboxes_for_condition_dataset(detections, 100, 100)

    assert len(selected) == 2
    assert selected[0][0] is detections[0]
    assert selected[1][0] is detections[2]


def test_condition_dataset_keeps_only_largest_when_other_confidence_is_low():
    detections = [
        RawDetection("building", 0.99, (0.0, 0.0, 80.0, 80.0)),
        RawDetection("building", 0.94, (10.0, 10.0, 30.0, 30.0)),
    ]

    selected = select_building_bboxes_for_condition_dataset(detections, 100, 100)

    assert len(selected) == 1
    assert selected[0][0] is detections[0]


def test_margin_is_clipped_to_image_edges():
    assert expand_bbox_with_margin((0.0, 10.0, 50.0, 60.0), 0.10, 100, 80) == (
        0.0,
        5.0,
        55.0,
        65.0,
    )


def test_center_crop_uses_configured_sixty_percent():
    bbox = make_center_crop_bbox(100, 80, 0.60)
    image = np.arange(80 * 100, dtype=np.int32).reshape(80, 100)

    crop = crop_image_by_bbox(image, bbox)

    assert bbox == pytest.approx((20.0, 16.0, 80.0, 64.0))
    assert crop.shape == (48, 60)
    assert crop[0, 0] == image[16, 20]


def test_invalid_or_invisible_boxes_are_ignored():
    detections = [
        RawDetection("building", 0.9, (10.0, 10.0, 10.0, 20.0)),
        RawDetection("building", 0.8, (120.0, 120.0, 140.0, 140.0)),
    ]

    assert select_largest_building_bbox(detections, 100, 100) is None
    assert select_center_nearest_building_bbox(detections, 100, 100) is None


def test_variable_ratio_crop_is_square_padded_without_distortion():
    image = np.full((40, 80, 3), 7, dtype=np.uint8)

    square, padding = pad_image_to_square(image, pad_value=114)

    assert square.shape == (80, 80, 3)
    assert padding == (0, 20, 0, 20)
    assert np.all(square[20:60] == 7)
    assert np.all(square[:20] == 114)
    assert np.all(square[60:] == 114)
