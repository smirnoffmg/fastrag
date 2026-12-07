from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from fastrag.api.http import Services
from fastrag.api.mcp import build_mcp
from fastrag.domain import Answer
from tests.test_http import FakePipeline


class RecordingPipeline(FakePipeline):
    def __init__(self) -> None:
        super().__init__()
        self.questions: list[str] = []

    async def ask(
        self, question: str, *, external: bool = True, top_k: int | None = None
    ) -> Answer:
        self.questions.append(question)
        return await super().ask(question, external=external, top_k=top_k)


def mcp_for(pipeline: RecordingPipeline, observed: list[Answer]) -> Any:
    services = Services(pipeline=pipeline, breakers={}, chunks=1)
    return build_mcp(lambda: services, observed.append)


@pytest.mark.anyio
@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
async def test_mcp_ask_has_the_same_limits_as_http(question: str) -> None:
    pipeline, observed = RecordingPipeline(), list[Answer]()
    async with Client(mcp_for(pipeline, observed)) as client:
        with pytest.raises(ToolError):
            await client.call_tool("ask", {"question": question})
    assert pipeline.questions == []


@pytest.mark.anyio
async def test_mcp_answers_are_counted_like_http_ones() -> None:
    pipeline, observed = RecordingPipeline(), list[Answer]()
    async with Client(mcp_for(pipeline, observed)) as client:
        result = await client.call_tool("ask", {"question": "отпуск?"})
    assert result.structured_content is not None
    assert result.structured_content["status"] == "answered"
    assert len(observed) == 1


@pytest.mark.anyio
async def test_mcp_search_rejects_an_overlong_query() -> None:
    async with Client(mcp_for(RecordingPipeline(), [])) as client:
        with pytest.raises(ToolError):
            await client.call_tool("search", {"query": "x" * 2001})
