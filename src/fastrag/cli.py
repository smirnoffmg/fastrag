import argparse
import asyncio
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import aiohttp
import uvicorn

from fastrag.adapters.local_models import load_reranker
from fastrag.adapters.models import OpenAIEmbedder
from fastrag.api.http import create_app
from fastrag.app import load_models, services
from fastrag.config import Settings, read_settings
from fastrag.evaluate import evaluate, write_outputs
from fastrag.evaluation import compare as comparison
from fastrag.evaluation.run import read_dev_set
from fastrag.evaluation.tracking import metric_names, run_params
from fastrag.indexing.build import EmptyDataset, build_index
from fastrag.ports import ModelUnavailable


def _at_least(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


async def _models(settings: Settings) -> int:
    """Fetches the reranker weights and checks that the embedding endpoint answers."""
    async with aiohttp.ClientSession() as session:
        models = await load_models(settings, session)
        try:
            await models.embedder.embed(["проверка"])
        except ModelUnavailable as e:
            print(f"embedding endpoint is not ready: {e}", file=sys.stderr)
            return 1
    print(f"{settings.models.reranker} is loaded, {settings.models.embedder} answers")
    return 0


async def _index(settings: Settings) -> int:
    if settings.dataset_path is None:
        print("DATA_DIR is not set", file=sys.stderr)
        return 2
    async with aiohttp.ClientSession() as session:
        models = await load_models(settings, session)
        try:
            result = await build_index(
                settings.dataset_path, settings.index_dir, settings.chunking, models.embedder
            )
        except EmptyDataset as e:
            print(f"index not published: {e}", file=sys.stderr)
            return 1
    print(
        f"{result.documents} documents, {result.chunks} chunks, {len(result.errors)} errors"
        f" -> {result.version_dir}"
    )
    return 0


def _eval(settings: Settings, args: argparse.Namespace) -> None:
    judge_model = None if args.judge is None else (args.judge or settings.models.llm)
    output = asyncio.run(
        evaluate(
            settings,
            args.dev,
            k=args.k,
            answers=not args.retrieval_only,
            judge_model=judge_model,
            repeats=args.repeats,
        )
    )
    artifacts = write_outputs(args.out, output)
    print(artifacts["eval.md"])
    if settings.mlflow_tracking_uri:
        # mlflow takes seconds to import; only eval runs need it.
        from fastrag.adapters.tracking import MlflowTracker

        version = (settings.index_dir / "current").resolve().name
        params = run_params(settings, version)
        params.update(
            {"eval.judge_model": judge_model or "none", "eval.repeats": str(args.repeats)}
        )
        run_id = MlflowTracker(settings.mlflow_tracking_uri, "fastrag").log_run(
            name=f"eval {args.dev.name} {version}",
            params=params,
            metrics=metric_names(output.retrieval) | metric_names(output.answers),
            artifacts=artifacts,
        )
        print(f"mlflow run {run_id}")


async def _compare(settings: Settings, args: argparse.Namespace) -> None:
    if settings.dataset_path is None:
        raise SystemExit("DATA_DIR is not set")
    items = read_dev_set(args.dev)
    matrix = comparison.read_matrix(args.matrix)
    m = settings.models
    tracker = None
    if settings.mlflow_tracking_uri:
        from fastrag.adapters.tracking import MlflowTracker

        tracker = MlflowTracker(settings.mlflow_tracking_uri, "fastrag-compare")
    async with aiohttp.ClientSession() as session:
        with tempfile.TemporaryDirectory(prefix="fastrag-compare-") as work_dir:
            rows = await comparison.compare(
                items,
                settings.dataset_path,
                Path(work_dir),
                matrix,
                make_embedder=lambda name: OpenAIEmbedder(
                    session,
                    settings.llm_base_url,
                    name,
                    settings.llm_api_key,
                    timeout_s=m.embedder_timeout_s,
                    batch_size=m.batch_size,
                ),
                make_reranker=lambda spec: load_reranker(
                    spec.name, spec.revision, settings.models_dir, batch_size=m.batch_size
                ),
                chunking=settings.chunking,
                retrieval=settings.retrieval,
                k=args.k,
                tracker=tracker,
                progress=lambda line: print(line, file=sys.stderr),
            )
    artifacts = comparison.write_outputs(args.out, rows, args.k)
    print(artifacts["compare.md"])
    if tracker is not None:
        run_id = tracker.log_run(
            f"compare table {args.dev.name}",
            {"dev_questions": str(len(items)), "k": str(args.k)},
            {},
            artifacts,
        )
        print(f"mlflow run {run_id}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="fastrag")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index", help="build the index from DATA_DIR")
    sub.add_parser("models", help="download the reranker weights and check the embedding endpoint")
    serve = sub.add_parser("serve", help="run the HTTP API and the MCP endpoint")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=None, help="default: PORT or 8000")
    ev = sub.add_parser("eval", help="compare the baseline and the final retrieval on a dev set")
    ev.add_argument("--dev", type=Path, required=True)
    ev.add_argument("--out", type=Path, default=Path("reports"))
    ev.add_argument("-k", type=_at_least(1), default=5)
    ev.add_argument("--retrieval-only", action="store_true", help="skip answer evaluation")
    ev.add_argument(
        "--judge",
        nargs="?",
        const="",
        default=None,
        metavar="MODEL",
        help="score answers with an LLM judge; MODEL defaults to the configured LLM",
    )
    ev.add_argument(
        "--repeats",
        type=_at_least(1),
        default=2,
        help="asks per question for stability; 1 skips the repeat check",
    )
    cmp = sub.add_parser("compare", help="compare embedders and rerankers on retrieval alone")
    cmp.add_argument("--dev", type=Path, required=True)
    cmp.add_argument("--matrix", type=Path, default=Path("compare.toml"))
    cmp.add_argument("--out", type=Path, default=Path("reports"))
    cmp.add_argument("-k", type=_at_least(1), default=5)
    args = parser.parse_args()

    settings = read_settings(args.config, os.environ)
    if args.command == "index":
        sys.exit(asyncio.run(_index(settings)))
    if args.command == "models":
        sys.exit(asyncio.run(_models(settings)))
    if args.command == "eval":
        _eval(settings, args)
        return
    if args.command == "compare":
        asyncio.run(_compare(settings, args))
        return
    uvicorn.run(
        create_app(lambda observe: services(settings, observe)),
        host=args.host,
        port=args.port or settings.port,
    )
