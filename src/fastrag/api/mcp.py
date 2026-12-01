from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP

if TYPE_CHECKING:
    from fastrag.api.http import Services


def build_mcp(current: Callable[[], "Services"]) -> FastMCP[Any]:
    from fastrag.api.http import answer_out, passage_out

    mcp: FastMCP[Any] = FastMCP("fastrag")

    @mcp.tool
    async def ask(question: str) -> dict[str, Any]:
        """Answer a question from the knowledge base with citations, or refuse."""
        return answer_out(await current().pipeline.ask(question)).model_dump()

    @mcp.tool
    async def search(query: str) -> list[dict[str, Any]]:
        """Return the local passages the answer would be built from, best first."""
        return [passage_out(p).model_dump() for p in await current().pipeline.search(query)]

    return mcp
