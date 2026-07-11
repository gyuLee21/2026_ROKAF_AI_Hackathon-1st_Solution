import numpy as np
import pytest

from bda_pipeline.calibration.camera_profile import CameraProfile, load_camera_profile, save_camera_profile
from bda_pipeline.calibration.undistort import undistort_image
from bda_pipeline.vision.preprocess import undistort_if_configured


def _profile() -> CameraProfile:
    return CameraProfile(
        name="dji_neo2",
        image_width=4,
        image_height=3,
        camera_matrix=[[1.0, 0.0, 2.0], [0.0, 1.0, 1.5], [0.0, 0.0, 1.0]],
        distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        reprojection_error=0.1,
        board_type="checkerboard",
        board_width=9,
        board_height=6,
        square_size_mm=25.0,
        source_image_count=8,
        calibrated_at="2026-07-11T00:00:00",
    )


def test_camera_profile_roundtrip(tmp_path):
    path = tmp_path / "dji_neo2.yaml"
    save_camera_profile(_profile(), path)

    loaded = load_camera_profile(path)

    assert loaded.name == "dji_neo2"
    assert loaded.image_width == 4
    assert loaded.image_height == 3
    assert loaded.distortion_coeffs == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_profile_shape_warning():
    warnings = _profile().validate_image_shape((9, 9, 3))

    assert warnings
    assert "does not match" in warnings[0]


def test_undistort_zero_distortion_preserves_shape():
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    output = undistort_image(image, _profile())

    assert output.shape == image.shape


def test_strict_undistort_rejects_camera_resolution_mismatch():
    image = np.zeros((9, 9, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match="does not match"):
        undistort_image(image, _profile(), strict=True)


def test_undistort_if_disabled_returns_raw_object():
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    output = undistort_if_configured(image, {"undistort_enabled": False})

    assert output is image


def test_undistort_if_profile_missing_returns_raw_object(tmp_path):
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    output = undistort_if_configured(
        image,
        {"undistort_enabled": True, "camera_profile": str(tmp_path / "missing.yaml")},
    )

    assert output is image


def test_required_undistort_rejects_missing_profile(tmp_path):
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match="required undistort"):
        undistort_if_configured(
            image,
            {
                "undistort_enabled": True,
                "required": True,
                "camera_profile": str(tmp_path / "missing.yaml"),
            },
        )
