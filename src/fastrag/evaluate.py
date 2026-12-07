"""Evaluation run: retrieval of the baseline against the final search, then
answers of three systems built by the same composition code as the service:
baseline (BM25 straight into the model), final, and final without external
sources, which shows that local quality does not depend on them."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from fastrag.adapters.models import ChatCompletionsLLM
from fastrag.app import (
    answer_pipeline,
    baseline_pipeline,
    chat_llm,
    external_sources,
    load_models,
    local_retriever,
)
from fastrag.config import Settings
from fastrag.evaluation.judge import Judge
from fastrag.evaluation.report import error_rows, render_report
from fastrag.evaluation.run import compare_rankers, doc_ranking, read_dev_set
from fastrag.evaluation.runner import ItemResult, run_system, summarize

Table = dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class EvalOutput:
    retrieval: Table
    answers: Table
    results: list[ItemResult]
    judged: bool


async def evaluate(
    settings: Settings,
    dev: Path,
    *,
    k: int,
    answers: bool,
    judge_model: str | None,
    repeats: int,
) -> EvalOutput:
    items = read_dev_set(dev)
    async with aiohttp.ClientSession() as session:
        models = await load_models(settings, session)
        retriever, _ = local_retriever(settings, models)
        bm25 = {i.id: doc_ranking(retriever.lexical_ids(i.question, k * 4)) for i in items}
        hybrid = {
            i.id: doc_ranking([p.chunk_id for p in await retriever.search(i.question, k * 4)])
            for i in items
        }
        retrieval = compare_rankers(items, {"bm25 (baseline)": bm25, "hybrid + rerank": hybrid}, k)
        if not answers:
            return EvalOutput(retrieval, {}, [], judged=False)

        llm = chat_llm(settings, session)
        external, _ = external_sources(settings, session, models.reranker)
        judge = (
            Judge(
                ChatCompletionsLLM(
                    session,
                    settings.llm_base_url,
                    judge_model,
                    settings.llm_api_key,
                    timeout_s=settings.models.llm_timeout_s,
                )
            )
            if judge_model
            else None
        )
        results = await run_system(
            "baseline",
            baseline_pipeline(settings, retriever, llm),
            items,
            retrieved=bm25,
            judge=judge,
            k=k,
        )
        results += await run_system(
            "final",
            answer_pipeline(settings, retriever, external, llm),
            items,
            retrieved=hybrid,
            repeats=repeats,
            robustness=True,
            judge=judge,
            k=k,
        )
        results += await run_system(
            "final_no_external",
            answer_pipeline(settings, retriever, None, llm),
            items,
            retrieved=hybrid,
            judge=judge,
            k=k,
        )
    return EvalOutput(retrieval, summarize(results), results, judged=judge is not None)


def write_outputs(out: Path, output: EvalOutput) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    report = render_report(output.retrieval, output.answers, output.results, judged=output.judged)
    errors = error_rows(output.results)
    artifacts: dict[str, Any] = {
        "retrieval.json": output.retrieval,
        "answers.json": output.answers,
        "eval.md": report,
    }
    (out / "retrieval.json").write_text(json.dumps(output.retrieval, indent=2), encoding="utf-8")
    (out / "answers.json").write_text(json.dumps(output.answers, indent=2), encoding="utf-8")
    (out / "eval.md").write_text(report, encoding="utf-8")
    with (out / "errors.jsonl").open("w", encoding="utf-8") as f:
        for row in errors:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return artifacts
