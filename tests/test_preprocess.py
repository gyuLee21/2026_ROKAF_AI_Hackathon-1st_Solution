from pathlib import Path

import pytest

from bda_pipeline.core.exceptions import ImageLoadError
from bda_pipeline.vision.preprocess import load_image


def test_unreadable_mission_image_raises_instead_of_using_synthetic(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not-an-image")

    with pytest.raises(ImageLoadError, match="failed to read mission image"):
        load_image(Path(path))
