"""LLM-as-a-judge for what cannot be checked by string matching: whether an
answer agrees with the reference, and whether a sentence is supported by the
fragments it cites (citation recall and precision, Liu et al., 2023).

A judge errs too, so its verdicts are spot-checked by hand before they go into
the report. An unparseable reply counts as negative, which errs on the strict side.
"""

import re
from collections.abc import Sequence

from fastrag.generation.llm import LLM
from fastrag.generation.prompt import Prompt

_FIRST_WORD = re.compile(r"\W*(\w+)")

CORRECTNESS = """Ты проверяешь ответ системы по эталону.
Ответь одним словом: CORRECT, если ответ системы по существу совпадает с эталоном
и не содержит противоречащих ему фактов, иначе INCORRECT."""

SUPPORT = """Ты проверяешь, подтверждается ли утверждение фрагментами документов.
Ответь одним словом: SUPPORTED, если утверждение целиком следует из фрагментов,
иначе NOT_SUPPORTED. Не используй знания вне фрагментов."""


def _verdict(reply: str) -> str:
    m = _FIRST_WORD.match(reply)
    return m.group(1).upper() if m else ""


class Judge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    async def correct(self, question: str, reference: str, answer: str) -> bool:
        user = f"Вопрос: {question}\nЭталон: {reference}\nОтвет системы: {answer}"
        return _verdict(await self.llm.complete(Prompt(CORRECTNESS, user, {}))) == "CORRECT"

    async def supported(self, sentence: str, fragments: Sequence[str]) -> bool:
        blocks = "\n\n".join(f"<fragment>\n{f}\n</fragment>" for f in fragments)
        user = f"{blocks}\n\nУтверждение: {sentence}"
        return _verdict(await self.llm.complete(Prompt(SUPPORT, user, {}))) == "SUPPORTED"
