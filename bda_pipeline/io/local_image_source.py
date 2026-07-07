"""Local folder image source."""

from __future__ import annotations

from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class LocalImageSource:
    def __init__(self, local_inbox: Path):
        self.local_inbox = local_inbox
        self.local_inbox.mkdir(parents=True, exist_ok=True)
        self._seen: set[Path] = set()

    def _images(self) -> list[Path]:
        files = [
            p
            for p in self.local_inbox.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_SUFFIXES
            and not p.name.endswith(".part")
        ]
        return sorted(files, key=lambda p: (p.stat().st_mtime, p.name))

    def get_latest_image(self) -> Path | None:
        images = self._images()
        return images[-1] if images else None

    def get_unprocessed_images(self) -> list[Path]:
        new_images = [p for p in self._images() if p not in self._seen]
        self._seen.update(new_images)
        return new_images

