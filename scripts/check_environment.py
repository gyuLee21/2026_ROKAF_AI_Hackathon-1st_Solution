"""Check that the BDA competition environment can import required packages."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bda_pipeline.core.runtime_preflight import run_environment_smoke


REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("yaml", "PyYAML"),
    ("requests", "requests"),
    ("jsonschema", "jsonschema"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("cv2", "opencv-contrib-python"),
    ("ultralytics", "ultralytics"),
    ("torchvision", "torchvision"),
    ("torch", "torch"),
    ("google.genai", "google-genai"),
    ("sahi", "sahi"),
    ("pytest", "pytest"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Also allocate a CUDA tensor; required for the competition mission config.",
    )
    parser.add_argument(
        "--skip-gemini",
        action="store_true",
        help="Do not include google-genai in the isolated native smoke test.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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

    smoke_ok, smoke_detail = run_environment_smoke(
        require_cuda=args.require_cuda,
        require_gemini=not args.skip_gemini,
    )
    if smoke_ok:
        print(f"[OK] isolated NumPy/OpenCV/PyTorch smoke test: {smoke_detail}")
    else:
        failed.append("native-runtime-smoke")
        print(f"[FAIL] {smoke_detail}")

    if failed:
        print("\nMissing or broken packages:")
        for package in failed:
            print(f"- {package}")
        return 1
    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
