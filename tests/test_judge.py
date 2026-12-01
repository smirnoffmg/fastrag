import pytest

from fastrag.evaluation.judge import Judge
from fastrag.generation.prompt import Prompt


class Scripted:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[Prompt] = []

    async def complete(self, prompt: Prompt) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


@pytest.mark.anyio
async def test_correctness_verdict_is_parsed_from_the_first_word() -> None:
    llm = Scripted("CORRECT — совпадает с эталоном", "incorrect")
    judge = Judge(llm)
    assert await judge.correct("Сколько дней?", "28 календарных дней", "28 дней")
    assert not await judge.correct("Сколько дней?", "28 календарных дней", "14 дней")
    assert "28 календарных дней" in llm.prompts[0].user


@pytest.mark.anyio
async def test_support_verdict_sees_only_the_cited_fragments() -> None:
    llm = Scripted("SUPPORTED", "NOT_SUPPORTED")
    judge = Judge(llm)
    assert await judge.supported("Отпуск 28 дней.", ["Ежегодный отпуск — 28 дней."])
    assert not await judge.supported("Суточные 900 рублей.", ["Суточные 700 рублей."])
    assert "Суточные 700 рублей." in llm.prompts[1].user


@pytest.mark.anyio
async def test_unparseable_reply_counts_as_negative() -> None:
    judge = Judge(Scripted("не знаю"))
    assert not await judge.supported("x", ["y"])
