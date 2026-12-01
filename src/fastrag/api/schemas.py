from typing import Literal

from pydantic import BaseModel, Field


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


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
