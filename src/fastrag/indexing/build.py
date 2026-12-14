"""Index build and load.

A build writes a new version directory and then repoints the `current` symlink
with os.replace, which is atomic: the service never sees a half-written index,
and an interrupted build leaves the previous version in place.
"""

import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastrag.config import ChunkingSettings
from fastrag.domain import Chunk, Document
from fastrag.indexing.chunk import chunk_document
from fastrag.indexing.loaders import load_file
from fastrag.indexing.normalize import normalize
from fastrag.indexing.report import DocumentError, Stage, write_report
from fastrag.indexing.walk import sha256, walk
from fastrag.ports import Embedder

EMBED_BATCH = 16
log = logging.getLogger(__name__)


class EmptyDataset(ValueError):
    """Nothing to index. Publishing would swap the working index for an empty one."""


@dataclass(frozen=True, slots=True)
class BuildResult:
    version_dir: Path
    documents: int
    chunks: int
    errors: list[DocumentError]


@dataclass(frozen=True, slots=True)
class Index:
    chunks: list[Chunk]
    vectors: list[list[float]]

    @property
    def documents(self) -> int:
        return len({c.doc_id for c in self.chunks})


def _read_document(path: Path) -> Document:
    sections = tuple(type(s)(s.locator, normalize(s.text)) for s in load_file(path))
    return Document(id=path.stem, title=path.stem, sha256=sha256(path), sections=sections)


def _documents_root(dataset: Path) -> Path:
    """A dataset as delivered keeps its documents in documents/ next to a README
    and manifest.jsonl that are not documents themselves."""
    documents = dataset / "documents"
    return documents if documents.is_dir() else dataset


def _next_version(index_dir: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    return index_dir / f"v{stamp}"


async def build_index(
    dataset: Path, index_dir: Path, chunking: ChunkingSettings, embedder: Embedder
) -> BuildResult:
    if not await asyncio.to_thread(dataset.is_dir):
        raise EmptyDataset(f"{dataset} is not a directory")
    errors: list[DocumentError] = []
    documents: list[Document] = []
    chunks: list[Chunk] = []
    seen: set[str] = set()
    dataset = _documents_root(dataset)
    for path in walk(dataset):
        rel = path.relative_to(dataset).as_posix()
        stage: Stage = "load"
        if path.stem in seen:
            errors.append(DocumentError(rel, stage, f"duplicate doc_id {path.stem!r}: skipped"))
            continue
        try:
            doc = _read_document(path)
            stage = "chunk"
            doc_chunks = chunk_document(doc, chunking.max_chars, chunking.overlap_chars)
        except (OSError, ValueError) as e:
            errors.append(DocumentError(rel, stage, f"{type(e).__name__}: {e}"))
            continue
        if not doc_chunks:
            errors.append(DocumentError(rel, "normalize", "no text after normalization"))
            continue
        seen.add(doc.id)
        documents.append(doc)
        chunks.extend(doc_chunks)
    if not documents:
        raise EmptyDataset(f"no documents to index in {dataset} ({len(errors)} failed)")

    vectors: list[list[float]] = []
    for i in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[i : i + EMBED_BATCH]
        vectors.extend(await embedder.embed([c.title + "\n" + c.text for c in batch]))

    version = await asyncio.to_thread(
        _publish, index_dir, chunks, vectors, documents, chunking, errors
    )
    return BuildResult(version, len(documents), len(chunks), errors)


def _publish(
    index_dir: Path,
    chunks: list[Chunk],
    vectors: list[list[float]],
    documents: list[Document],
    chunking: ChunkingSettings,
    errors: list[DocumentError],
) -> Path:
    index_dir.mkdir(parents=True, exist_ok=True)
    version = _next_version(index_dir)
    version.mkdir()
    with (version / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    (version / "vectors.json").write_text(json.dumps(vectors), encoding="utf-8")
    manifest = {"documents": {d.id: d.sha256 for d in documents}, "chunking": asdict(chunking)}
    (version / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(errors, version / "errors.json")

    tmp_link = index_dir / "current.tmp"
    tmp_link.unlink(missing_ok=True)
    tmp_link.symlink_to(version.name)
    os.replace(tmp_link, index_dir / "current")
    return version


def load_index_or_empty(index_dir: Path) -> Index:
    """An absent index serves as an empty one: the service starts and /ready
    reports it is not ready. Answers then come from external sources only, or
    are refusals when those are off."""
    if not (index_dir / "current").exists():
        log.warning("no index in %s: serving an empty one", index_dir)
        return Index([], [])
    return load_index(index_dir)


def load_index(index_dir: Path) -> Index:
    # Resolved once, so a rebuild that repoints `current` between the two reads
    # cannot pair chunks of one version with vectors of another.
    current = (index_dir / "current").resolve()
    with (current / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    vectors = json.loads((current / "vectors.json").read_text(encoding="utf-8"))
    return Index(chunks, vectors)
