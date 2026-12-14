import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from fastrag.config import ChunkingSettings
from fastrag.indexing.build import build_index, load_index


class LengthEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]


@pytest.mark.anyio
async def test_bad_file_goes_to_report_and_does_not_stop_the_build(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "ok.txt").write_text("Отпуск 28 дней.", encoding="utf-8")
    (data / "broken.txt").write_bytes(b"\xff\xfe\xfa")
    (data / "img.xyz").write_bytes(b"1")
    index_dir = tmp_path / "index"

    result = await build_index(data, index_dir, ChunkingSettings(1600, 200), LengthEmbedder())

    assert result.documents == 1
    assert {(e.path, e.stage) for e in result.errors} == {
        ("broken.txt", "load"),
        ("img.xyz", "load"),
    }
    report = json.loads((result.version_dir / "errors.json").read_text(encoding="utf-8"))
    assert len(report) == 2
    index = load_index(index_dir)
    assert [c.doc_id for c in index.chunks] == ["ok"]
    assert index.vectors == [[float(len("ok\nОтпуск 28 дней.")), 1.0]]


@pytest.mark.anyio
async def test_rebuild_switches_current_to_the_new_version(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("один", encoding="utf-8")
    index_dir = tmp_path / "index"
    first = await build_index(data, index_dir, ChunkingSettings(1600, 200), LengthEmbedder())
    (data / "b.txt").write_text("два", encoding="utf-8")
    second = await build_index(data, index_dir, ChunkingSettings(1600, 200), LengthEmbedder())

    assert first.version_dir != second.version_dir
    assert first.version_dir.exists()
    assert {c.doc_id for c in load_index(index_dir).chunks} == {"a", "b"}


def test_missing_index_loads_as_empty(tmp_path: Path) -> None:
    from fastrag.indexing.build import load_index_or_empty

    index = load_index_or_empty(tmp_path / "nothing")
    assert index.chunks == [] and index.vectors == []


@pytest.mark.anyio
async def test_missing_dataset_fails_and_keeps_the_current_index(tmp_path: Path) -> None:
    from fastrag.indexing.build import EmptyDataset

    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("один", encoding="utf-8")
    index_dir = tmp_path / "index"
    await build_index(data, index_dir, ChunkingSettings(1600, 200), LengthEmbedder())
    before = (index_dir / "current").resolve()

    with pytest.raises(EmptyDataset, match="not a directory"):
        await build_index(
            tmp_path / "typo", index_dir, ChunkingSettings(1600, 200), LengthEmbedder()
        )
    assert (index_dir / "current").resolve() == before


@pytest.mark.anyio
async def test_dataset_without_usable_documents_is_not_published(tmp_path: Path) -> None:
    from fastrag.indexing.build import EmptyDataset

    data = tmp_path / "data"
    data.mkdir()
    (data / "img.xyz").write_bytes(b"1")
    index_dir = tmp_path / "index"

    with pytest.raises(EmptyDataset, match="no documents"):
        await build_index(data, index_dir, ChunkingSettings(1600, 200), LengthEmbedder())
    assert not (index_dir / "current").exists()


@pytest.mark.anyio
async def test_doc_id_is_the_file_name_without_extension_and_a_repeat_is_reported(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "A-HR-001.txt").write_text("один", encoding="utf-8")
    (data / "sub" / "A-HR-001.md").write_text("двойник", encoding="utf-8")
    (data / "sub" / "A-HR-002.txt").write_text("два", encoding="utf-8")

    result = await build_index(
        data, tmp_path / "index", ChunkingSettings(1600, 200), LengthEmbedder()
    )

    assert result.documents == 2
    assert {c.doc_id for c in load_index(tmp_path / "index").chunks} == {"A-HR-001", "A-HR-002"}
    assert [(e.path, e.stage) for e in result.errors] == [("sub/A-HR-001.md", "load")]
    assert "duplicate doc_id" in result.errors[0].message


@pytest.mark.anyio
async def test_dataset_root_indexes_only_its_documents_folder(tmp_path: Path) -> None:
    data = tmp_path / "Dataset_B"
    (data / "documents").mkdir(parents=True)
    (data / "documents" / "B-HR-001.txt").write_text("Отпуск 28 дней.", encoding="utf-8")
    (data / "README.md").write_text("# Dataset B", encoding="utf-8")
    (data / "manifest.jsonl").write_text("{}", encoding="utf-8")

    result = await build_index(
        data, tmp_path / "index", ChunkingSettings(1600, 200), LengthEmbedder()
    )

    assert (result.documents, result.errors) == (1, [])
