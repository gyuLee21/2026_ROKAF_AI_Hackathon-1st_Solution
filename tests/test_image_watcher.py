from pathlib import Path

from bda_pipeline.io.image_watcher import DirectoryImageWatcher, ImageWatchService


def test_directory_watcher_waits_for_stable_file_and_ignores_partial(tmp_path: Path):
    image = tmp_path / "image.jpg"
    partial = tmp_path / "other.jpg.part"
    image.write_bytes(b"first")
    partial.write_bytes(b"partial")
    watcher = DirectoryImageWatcher(tmp_path, stable_polls=2)

    assert watcher.poll_ready() == []
    image.write_bytes(b"changed-size")
    assert watcher.poll_ready() == []
    assert watcher.poll_ready() == [image]
    assert watcher.poll_ready() == []


def test_image_watch_service_routes_all_images_in_fifo_order(tmp_path: Path):
    paths = []
    for index in range(3):
        path = tmp_path / f"image_{index}.jpg"
        path.write_bytes(f"image-{index}".encode())
        paths.append(path)

    watcher = DirectoryImageWatcher(tmp_path, stable_polls=1)
    service = ImageWatchService(watcher, poll_sec=0.01)
    routed: list[Path] = []

    stats = service.run(routed.append, max_images=3)

    assert routed == paths
    assert stats.discovered == 3
    assert stats.processed == 3
    assert stats.failed == 0


def test_directory_watcher_can_ignore_files_present_at_start(tmp_path: Path):
    old_image = tmp_path / "old.jpg"
    old_image.write_bytes(b"old")
    watcher = DirectoryImageWatcher(tmp_path, stable_polls=1, ignore_existing_on_start=True)

    assert watcher.poll_ready() == []
    new_image = tmp_path / "new.jpg"
    new_image.write_bytes(b"new")
    assert watcher.poll_ready() == [new_image]


def test_image_watch_service_runs_idle_handler_while_waiting(tmp_path: Path):
    watcher = DirectoryImageWatcher(tmp_path, stable_polls=1)
    service = ImageWatchService(watcher, poll_sec=0.01)
    idle_calls: list[int] = []

    def _idle():
        idle_calls.append(1)
        if len(idle_calls) == 2:
            image = tmp_path / "arrived.jpg"
            image.write_bytes(b"image")

    stats = service.run(lambda path: None, max_images=1, idle_handler=_idle)

    assert stats.processed == 1
    assert len(idle_calls) >= 2
