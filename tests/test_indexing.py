import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import docx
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


def make_docx(tmp_path: Path, build: Callable[[Any], None], name: str = "d.docx") -> Path:
    document = docx.Document()
    build(document)
    path = tmp_path / name
    document.save(str(path))
    return path


def test_docx_headings_become_section_locators(tmp_path: Path) -> None:
    def build(d: Any) -> None:
        d.add_heading("Положение", 1)
        d.add_paragraph("Общие")
        d.add_heading("Отпуск", 2)
        d.add_paragraph("28 дней")

    sections = load_file(make_docx(tmp_path, build))
    assert [(s.locator, s.text) for s in sections] == [
        ("Положение", "Общие"),
        ("Положение > Отпуск", "28 дней"),
    ]


def test_docx_text_before_the_first_heading_has_an_empty_locator(tmp_path: Path) -> None:
    [section] = load_file(make_docx(tmp_path, lambda d: d.add_paragraph("Вступление")))
    assert (section.locator, section.text) == ("", "Вступление")


def test_docx_table_rows_stay_in_place_with_cells_separated(tmp_path: Path) -> None:
    def build(d: Any) -> None:
        d.add_heading("Тарифы", 1)
        d.add_paragraph("До")
        table = d.add_table(rows=2, cols=2)
        for cells, texts in zip(table.rows, [("Вид", "Сумма"), ("Суточные", "700")], strict=True):
            for cell, text in zip(cells.cells, texts, strict=True):
                cell.text = text
        d.add_paragraph("После")

    [section] = load_file(make_docx(tmp_path, build))
    assert section.text == "До\nВид | Сумма\nСуточные | 700\nПосле"


def test_docx_merged_cell_is_read_once(tmp_path: Path) -> None:
    def build(d: Any) -> None:
        table = d.add_table(rows=1, cols=3)
        a, b, c = table.rows[0].cells
        a.merge(b).text = "Итого"
        c.text = "5"

    [section] = load_file(make_docx(tmp_path, build))
    assert section.text == "Итого | 5"


def test_docx_nested_table_text_is_not_lost(tmp_path: Path) -> None:
    def build(d: Any) -> None:
        outer = d.add_table(rows=1, cols=1)
        cell = outer.rows[0].cells[0]
        cell.paragraphs[0].text = "Снаружи"
        inner = cell.add_table(rows=1, cols=2)
        inner.rows[0].cells[0].text = "а"
        inner.rows[0].cells[1].text = "б"

    [section] = load_file(make_docx(tmp_path, build))
    assert "Снаружи" in section.text
    assert "а | б" in section.text


def test_docx_empty_paragraphs_are_dropped(tmp_path: Path) -> None:
    def build(d: Any) -> None:
        for text in ("a", "", "   ", "b"):
            d.add_paragraph(text)

    [section] = load_file(make_docx(tmp_path, build))
    assert section.text == "a\nb"


def test_broken_docx_is_a_value_error_the_indexer_can_report(tmp_path: Path) -> None:
    not_a_zip = tmp_path / "x.docx"
    not_a_zip.write_bytes(b"plain text")
    no_body = tmp_path / "y.docx"
    with zipfile.ZipFile(no_body, "w") as z:
        z.writestr("other.xml", "<a/>")
    for path in (not_a_zip, no_body):
        with pytest.raises(ValueError, match="docx"):
            load_file(path)
