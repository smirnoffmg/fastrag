from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

from fastmcp import FastMCP
from pydantic import Field

from fastrag.api.schemas import DEFAULT_TOP_K, MAX_TOP_K, Mode, Question
from fastrag.domain import Answer

if TYPE_CHECKING:
    from fastrag.api.http import Services


def build_mcp(
    current: Callable[[], "Services"], observe_answer: Callable[[Answer], None]
) -> FastMCP[Any]:
    from fastrag.api.http import answer_out, passage_out

    mcp: FastMCP[Any] = FastMCP("fastrag")

    @mcp.tool
    async def ask(
        question: Question,
        mode: Mode = "local_only",
        top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = DEFAULT_TOP_K,
    ) -> dict[str, Any]:
        """Answer a question from the knowledge base with sources, or report
        insufficient evidence."""
        answer = await current().pipeline.ask(
            question, external=mode == "local_plus_external", top_k=top_k
        )
        observe_answer(answer)
        return answer_out(answer).model_dump()

    @mcp.tool
    async def search(query: Question) -> list[dict[str, Any]]:
        """Return the local passages the answer would be built from, best first."""
        return [passage_out(p).model_dump() for p in await current().pipeline.search(query)]

    return mcp
