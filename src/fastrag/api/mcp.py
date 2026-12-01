from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP

from fastrag.api.schemas import Question
from fastrag.domain import Answer

if TYPE_CHECKING:
    from fastrag.api.http import Services


def build_mcp(
    current: Callable[[], "Services"], observe_answer: Callable[[Answer], None]
) -> FastMCP[Any]:
    from fastrag.api.http import answer_out, passage_out

    mcp: FastMCP[Any] = FastMCP("fastrag")

    @mcp.tool
    async def ask(question: Question) -> dict[str, Any]:
        """Answer a question from the knowledge base with citations, or refuse."""
        answer = await current().pipeline.ask(question)
        observe_answer(answer)
        return answer_out(answer).model_dump()

    @mcp.tool
    async def search(query: Question) -> list[dict[str, Any]]:
        """Return the local passages the answer would be built from, best first."""
        return [passage_out(p).model_dump() for p in await current().pipeline.search(query)]

    return mcp
