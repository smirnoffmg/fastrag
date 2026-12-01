from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

# One limit for every entry point: HTTP and MCP.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class AskIn(BaseModel):
    question: Question


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    locator: str
    origin: Literal["local", "external"]


class AnswerOut(BaseModel):
    answer: str
    citations: list[CitationOut]
    refused: bool
    reason: Literal["insufficient_evidence", "no_valid_citations", "model_unavailable"] | None
    external: dict[str, Literal["ok", "unavailable", "not_used"]]


class PassageOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    locator: str
    text: str
    origin: Literal["local", "external"]
    score: float
