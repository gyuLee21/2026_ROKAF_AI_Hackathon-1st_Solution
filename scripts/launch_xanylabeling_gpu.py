import os
import sys


if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import onnxruntime as ort


os.environ.setdefault("X_ANYLABELING_DEVICE", "GPU")
ort.preload_dlls(directory="")

from anylabeling.app import main


if __name__ == "__main__":
    raise SystemExit(main())
