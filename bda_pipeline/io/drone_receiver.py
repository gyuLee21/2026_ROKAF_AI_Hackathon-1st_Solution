"""ADB-based DJI album receiver."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from bda_pipeline.io.local_image_source import IMAGE_SUFFIXES


class ADBDroneReceiver:
    def __init__(
        self,
        shell_path: str,
        local_inbox: Path,
        poll_sec: float = 3.0,
        ignore_existing_on_start: bool = True,
    ):
        self.shell_path = shell_path.rstrip("/")
        self.local_inbox = local_inbox
        self.poll_sec = poll_sec
        self.local_inbox.mkdir(parents=True, exist_ok=True)
        self.adb = shutil.which("adb")
        if self.adb is None:
            raise RuntimeError("adb executable was not found on PATH.")
        self._seen = set(self._list_remote_files()) if ignore_existing_on_start else set()

    def _run(self, args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.adb, *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _list_remote_files(self) -> list[str]:
        try:
            result = self._run(["shell", "ls", "-1", self.shell_path])
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"failed to list drone album: {exc.stderr}") from exc
        names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return [n for n in names if Path(n).suffix.lower() in IMAGE_SUFFIXES]

    def _pull(self, name: str) -> Path:
        safe_name = f"drone_{int(time.time())}_{Path(name).name}"
        final_path = self.local_inbox / safe_name
        tmp_path = final_path.with_suffix(final_path.suffix + ".part")
        remote = f"{self.shell_path}/{name}"
        self._run(["pull", remote, str(tmp_path)], timeout=60)
        os.replace(tmp_path, final_path)
        return final_path

    def poll_new_images(self) -> list[Path]:
        current = set(self._list_remote_files())
        new_names = sorted(current - self._seen)
        self._seen.update(new_names)
        return [self._pull(name) for name in new_names]

    def wait_for_new_image(self, timeout_sec: float | None = None) -> Path:
        started = time.time()
        while True:
            new_images = self.poll_new_images()
            if new_images:
                return new_images[0]
            if timeout_sec is not None and time.time() - started > timeout_sec:
                raise TimeoutError("timed out waiting for a new drone image")
            time.sleep(self.poll_sec)

