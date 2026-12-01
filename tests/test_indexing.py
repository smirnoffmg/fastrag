from pathlib import Path

import pytest

from fastrag.domain import Document, Section
from fastrag.indexing.chunk import chunk_document
from fastrag.indexing.loaders import UnsupportedFormat, load_file
from fastrag.indexing.normalize import normalize


def doc(*sections: Section) -> Document:
    return Document(id="regl.md", title="Регламент", sha256="x", sections=sections)


def test_short_sections_stay_whole_one_chunk_each() -> None:
    chunks = chunk_document(
        doc(Section("Отпуск", "Отпуск 28 дней."), Section("Больничный", "Справка.")),
        max_chars=100,
        overlap_chars=10,
    )
    assert [(c.id, c.locator, c.text) for c in chunks] == [
        ("regl.md#0", "Отпуск", "Отпуск 28 дней."),
        ("regl.md#1", "Больничный", "Справка."),
    ]


def test_long_section_is_cut_by_words_with_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(30))
    chunks = chunk_document(doc(Section("Длинный", text)), max_chars=30, overlap_chars=8)
    assert all(len(c.text) <= 30 for c in chunks)
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    joined = {w for c in chunks for w in c.text.split()}
    assert joined == set(text.split())


def test_chunking_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_document(doc(Section("", "a")), max_chars=10, overlap_chars=10)


def test_normalize_joins_hyphenated_line_breaks_and_collapses_spaces() -> None:
    assert normalize("инструк-\nция   по\tохране\n\n\nтруда ") == "инструкция по охране\n\nтруда"


def test_markdown_sections_carry_heading_path(tmp_path: Path) -> None:
    p = tmp_path / "a.md"
    p.write_text("Вступление\n# Отпуск\nТекст.\n## Перенос\nЕщё.\n", encoding="utf-8")
    sections = load_file(p)
    assert [(s.locator, s.text.strip()) for s in sections] == [
        ("", "Вступление"),
        ("Отпуск", "Текст."),
        ("Отпуск > Перенос", "Ещё."),
    ]


def test_unknown_extension_is_unsupported(tmp_path: Path) -> None:
    p = tmp_path / "a.xyz"
    p.write_bytes(b"1")
    with pytest.raises(UnsupportedFormat):
        load_file(p)


def test_hash_without_a_space_before_it_belongs_to_the_heading(tmp_path: Path) -> None:
    p = tmp_path / "a.md"
    p.write_text("# Язык C#\nТекст.\n## Итоги ##\nЕщё.\n", encoding="utf-8")
    assert [s.locator for s in load_file(p)] == ["Язык C#", "Язык C# > Итоги"]


def test_hash_lines_inside_code_fences_are_not_headings(tmp_path: Path) -> None:
    p = tmp_path / "a.md"
    p.write_text("# Сборка\n```bash\n# установить\nmake\n```\n~~~\n# ещё\n~~~\n", encoding="utf-8")
    [section] = load_file(p)
    assert section.locator == "Сборка"
    assert "# установить" in section.text and "# ещё" in section.text
