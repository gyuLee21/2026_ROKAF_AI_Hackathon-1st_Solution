from pathlib import Path

from bda_pipeline.io.async_artifacts import AsyncArtifactWriter


def test_async_artifact_writer_runs_and_flushes(tmp_path: Path):
    writer = AsyncArtifactWriter()
    output = tmp_path / "artifact.txt"

    writer.submit("write", output.write_text, "ready", "utf-8")

    assert writer.flush(1.0) is True
    writer.close()
    assert output.read_text(encoding="utf-8") == "ready"


def test_async_artifact_writer_copies_input(tmp_path: Path):
    source = tmp_path / "source.jpg"
    destination = tmp_path / "archive" / "source.jpg"
    source.write_bytes(b"image")
    writer = AsyncArtifactWriter()

    writer.submit_copy(source, destination)

    assert writer.flush(1.0) is True
    writer.close()
    assert destination.read_bytes() == b"image"
