from typing import Protocol

from fastrag.generation.prompt import Prompt


class LLM(Protocol):
    async def complete(self, prompt: Prompt) -> str: ...
