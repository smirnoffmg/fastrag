from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Origin = Literal["local", "external"]
SourceStatus = Literal["ok", "unavailable", "timeout", "not_used"]
RefusalReason = Literal["insufficient_evidence", "no_valid_citations", "model_unavailable"]


@dataclass(frozen=True, slots=True)
class Section:
    locator: str
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    title: str
    sha256: str
    sections: tuple[Section, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    locator: str
    text: str


@dataclass(frozen=True, slots=True)
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    locator: str
    text: str
    origin: Origin
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    chunk_id: str
    doc_id: str
    title: str
    locator: str
    origin: Origin


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    citations: tuple[Citation, ...]
    refused: bool
    reason: RefusalReason | None
    external: Mapping[str, SourceStatus]
    # Fragments given to the model, in label order: [S1] is evidence[0].
    evidence: tuple[Passage, ...] = ()
    # Best candidates of the merged search, kept on refusals too: the checker
    # computes HitRate@k from them.
    retrieved: tuple[Passage, ...] = ()
