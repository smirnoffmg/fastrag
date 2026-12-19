"""Wire formats of the check contract (Case 4, «Единый минимальный контракт проверки»)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# One limit for every entry point: HTTP and MCP.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Mode = Literal["local_only", "local_plus_external"]
AnswerStatus = Literal["answered", "insufficient_evidence", "error"]
ExternalStatus = Literal["ok", "disabled", "unavailable", "timeout", "error"]
SourceType = Literal["local", "external"]

DEFAULT_TOP_K = 5
MAX_TOP_K = 50


class AskIn(BaseModel):
    question: Question
    mode: Mode = "local_only"
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


class SourceOut(BaseModel):
    doc_id: str
    source_type: SourceType
    excerpt: str
    url: str | None
    chunk_id: str


class RetrievedOut(BaseModel):
    doc_id: str
    source_type: SourceType
    rank: int
    score: float
    excerpt: str
    chunk_id: str
    title: str
    section: str | None
    url: str | None


class ExternalSourceOut(BaseModel):
    used: bool
    status: ExternalStatus


class AnswerOut(BaseModel):
    status: AnswerStatus
    answer: str
    sources: list[SourceOut]
    retrieved: list[RetrievedOut]
    external_source: ExternalSourceOut
    error_message: str | None = None


class IndexIn(BaseModel):
    data_dir: str | None = None


class IndexOut(BaseModel):
    status: Literal["ok"]
    documents_indexed: int
    chunks_indexed: int
    elapsed_sec: float
    documents_failed: int
    errors_report: str


class ErrorOut(BaseModel):
    status: Literal["error"]
    error_message: str


class PassageOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    locator: str
    text: str
    origin: SourceType
    score: float
