"""Check that the BDA competition environment can import required packages."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("yaml", "PyYAML"),
    ("requests", "requests"),
    ("jsonschema", "jsonschema"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("cv2", "opencv-contrib-python"),
    ("ultralytics", "ultralytics"),
    ("torch", "torch"),
    ("google.genai", "google-genai"),
    ("sahi", "sahi"),
    ("pytest", "pytest"),
]


def main() -> int:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "bda_pipeline_ultralytics"))
    print(f"python: {sys.version}")
    failed: list[str] = []
    for module_name, package_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            try:
                package_version = version(package_name)
            except PackageNotFoundError:
                package_version = getattr(module, "__version__", "unknown")
            print(f"[OK] {package_name} import as {module_name} version={package_version}")
        except Exception as exc:
            failed.append(package_name)
            print(f"[FAIL] {package_name} import as {module_name}: {exc}")

    try:
        import cv2

        has_aruco = hasattr(cv2, "aruco")
        print(f"[OK] cv2.aruco available={has_aruco}")
        if not has_aruco:
            failed.append("opencv-contrib-python(cv2.aruco)")
    except Exception:
        pass

    if failed:
        print("\nMissing or broken packages:")
        for package in failed:
            print(f"- {package}")
        return 1
    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
