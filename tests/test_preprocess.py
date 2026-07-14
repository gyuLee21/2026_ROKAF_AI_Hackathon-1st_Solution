from pathlib import Path

import numpy as np
import pytest

from bda_pipeline.calibration.camera_profile import CameraProfile, save_camera_profile
from bda_pipeline.core.exceptions import ImageLoadError
from bda_pipeline.vision.preprocess import ImagePreprocessor, load_image, save_image


def test_unreadable_mission_image_raises_instead_of_using_synthetic(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not-an-image")

    with pytest.raises(ImageLoadError, match="failed to read mission image"):
        load_image(Path(path))


def test_image_io_supports_unicode_windows_paths(tmp_path):
    path = tmp_path / "한글 경로" / "화재.png"
    image = np.full((12, 16, 3), 73, dtype=np.uint8)

    assert save_image(path, image)
    loaded = load_image(path)

    assert np.array_equal(loaded, image)


def _profile(path: Path) -> Path:
    return save_camera_profile(
        CameraProfile(
            name="test",
            image_width=32,
            image_height=24,
            camera_matrix=[[20.0, 0.0, 16.0], [0.0, 20.0, 12.0], [0.0, 0.0, 1.0]],
            distortion_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        path,
    )


def test_image_preprocessor_reuses_undistort_maps(tmp_path):
    preprocessor = ImagePreprocessor(
        {"undistort_enabled": True, "required": True, "camera_profile": str(_profile(tmp_path / "camera.yaml"))}
    )
    image = np.zeros((24, 32, 3), dtype=np.uint8)

    assert preprocessor.process(image).shape == image.shape
    assert preprocessor.process(image).shape == image.shape
    assert preprocessor.cached_map_count == 1


def test_image_preprocessor_rejects_unexpected_required_resolution(tmp_path):
    preprocessor = ImagePreprocessor(
        {"undistort_enabled": True, "required": True, "camera_profile": str(_profile(tmp_path / "camera.yaml"))}
    )

    with pytest.raises(RuntimeError, match="does not match input"):
        preprocessor.process(np.zeros((12, 16, 3), dtype=np.uint8))
