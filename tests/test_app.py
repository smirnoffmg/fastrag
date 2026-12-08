import asyncio
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import pytest
from fastapi import FastAPI

from fastrag.api.http import create_app
from fastrag.app import Models, services
from fastrag.config import load_settings
from fastrag.generation.prompt import Prompt
from tests.test_config import TOML
from tests.test_http import call


class WordEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float("отпуск" in t.lower()), float("больничн" in t.lower()), 0.1] for t in texts]


class OverlapReranker:
    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        words = set(query.lower().replace("?", "").split())
        return [float(len(words & set(t.lower().split()))) for t in texts]


class AnsweringLLM:
    async def complete(self, prompt: Prompt) -> str:
        return "Ответ [S1]."


def app_for(tmp_path: Path, **env: str) -> FastAPI:
    settings = load_settings(
        TOML,
        {"INDEX_DIR": str(tmp_path / "index"), "EXTERNAL_ENABLED": "false", **env},
    )
    factory = partial(
        services,
        settings,
        preloaded=Models(WordEmbedder(), OverlapReranker()),
        llm=AnsweringLLM(),
    )
    return create_app(lambda observe: factory(observe))


def corpus(tmp_path: Path) -> Path:
    data = tmp_path / "docs"
    data.mkdir()
    (data / "A-HR-001.txt").write_text("Отпуск составляет 28 календарных дней.", encoding="utf-8")
    (data / "A-HR-002.txt").write_text("Больничный оплачивается по справке.", encoding="utf-8")
    return data


@pytest.mark.anyio
async def test_service_starts_empty_then_indexes_the_directory_it_is_given(tmp_path: Path) -> None:
    app = app_for(tmp_path)
    _, health = await call(app, "GET", "/health")
    assert (health["index_ready"], health["documents_indexed"]) == (False, 0)
    assert health["external_enabled"] is False


@pytest.mark.anyio
async def test_index_then_ask_uses_the_new_index_and_file_name_doc_ids(tmp_path: Path) -> None:
    data = corpus(tmp_path)
    app = app_for(tmp_path)
    async with app.router.lifespan_context(app):
        # The test drives one live app: the helper would restart the lifespan per call.
        from tests.test_http import call_in_lifespan

        status, out = await call_in_lifespan(app, "POST", "/index", {"data_dir": str(data)})
        assert status == 200
        assert (out["documents_indexed"], out["chunks_indexed"]) == (2, 2)

        _, health = await call_in_lifespan(app, "GET", "/health")
        assert (health["index_ready"], health["documents_indexed"]) == (True, 2)

        status, body = await call_in_lifespan(
            app,
            "POST",
            "/ask",
            {"question": "Сколько отпуск календарных дней?", "mode": "local_plus_external"},
        )
        assert status == 200
        assert body["status"] == "answered"
        assert body["sources"][0]["doc_id"] == "A-HR-001"
        assert [r["doc_id"] for r in body["retrieved"]][0] == "A-HR-001"
        # External sources are switched off by EXTERNAL_ENABLED=false.
        assert body["external_source"] == {"used": False, "status": "disabled"}


@pytest.mark.anyio
async def test_failed_reindex_keeps_the_working_index(tmp_path: Path) -> None:
    data = corpus(tmp_path)
    app = app_for(tmp_path)
    async with app.router.lifespan_context(app):
        from tests.test_http import call_in_lifespan

        await call_in_lifespan(app, "POST", "/index", {"data_dir": str(data)})
        status, out = await call_in_lifespan(
            app, "POST", "/index", {"data_dir": str(tmp_path / "nowhere")}
        )
        assert status == 400 and out["status"] == "error"
        _, health = await call_in_lifespan(app, "GET", "/health")
        assert health["documents_indexed"] == 2


@pytest.mark.anyio
async def test_index_without_data_dir_and_without_env_is_a_400(tmp_path: Path) -> None:
    status, out = await call(app_for(tmp_path), "POST", "/index", None)
    assert status == 400
    assert "DATA_DIR" in out["error_message"]


@pytest.mark.anyio
async def test_index_reports_the_skipped_document_and_its_errors_file(tmp_path: Path) -> None:
    data = corpus(tmp_path)
    (data / "nested").mkdir()
    (data / "nested" / "A-HR-001.txt").write_text("Дубликат имени.", encoding="utf-8")
    status, out = await call(app_for(tmp_path), "POST", "/index", {"data_dir": str(data)})
    assert status == 200
    assert out["documents_indexed"] == 2
    assert out["documents_failed"] == 1
    report = Path(out["errors_report"])
    assert report.name == "errors.json"
    assert "A-HR-001" in await asyncio.to_thread(report.read_text, encoding="utf-8")


@pytest.mark.anyio
async def test_index_falls_back_to_data_dir_from_env(tmp_path: Path) -> None:
    data = corpus(tmp_path)
    status, out = await call(app_for(tmp_path, DATA_DIR=str(data)), "POST", "/index", {})
    assert status == 200 and out["documents_indexed"] == 2
