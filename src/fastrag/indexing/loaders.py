"""Format loaders, chosen by file extension.

A new format is a new function in LOADERS; nothing else in the indexer changes.
"""

import io
import re
from collections.abc import Callable
from pathlib import Path

import docx
from docx.table import Table, _Cell

from fastrag.domain import Section


class UnsupportedFormat(ValueError):
    pass


Loader = Callable[[bytes], list[Section]]

# CommonMark: a closing run of # counts only after a space, so "C#" keeps its #.
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def load_text(raw: bytes) -> list[Section]:
    return [Section("", raw.decode("utf-8"))]


def load_markdown(raw: bytes) -> list[Section]:
    sections: list[Section] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(Section(" > ".join(path), body))
        lines.clear()

    fence = ""
    for line in raw.decode("utf-8").splitlines():
        if f := _FENCE.match(line):
            mark = f.group(1)
            if not fence:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence):
                fence = ""
        m = None if fence or f else _HEADING.match(line)
        if m is None:
            lines.append(line)
            continue
        flush()
        level = len(m.group(1))
        del path[level - 1 :]
        path.extend([""] * (level - 1 - len(path)))
        path.append(m.group(2))
    flush()
    return sections


_DOCX_HEADING = re.compile(r"^(?:heading|заголовок)\s*(\d)$", re.IGNORECASE)


def _cell_lines(cell: _Cell) -> list[str]:
    lines: list[str] = []
    for block in cell.iter_inner_content():
        if isinstance(block, Table):
            lines.extend(_table_lines(block))
        elif text := block.text.strip():
            lines.append(text)
    return lines


def _table_lines(table: Table) -> list[str]:
    lines: list[str] = []
    for row in table.rows:
        # python-docx returns a merged cell once per grid column it spans.
        unique = {id(c._tc): c for c in row.cells}.values()
        cells = [" ".join(_cell_lines(c)) for c in unique]
        if line := " | ".join(c for c in cells if c):
            lines.append(line)
    return lines


def _docx_blocks(raw: bytes) -> list[tuple[int, str]]:
    """(heading level, text) in document order; level 0 is body text."""
    blocks: list[tuple[int, str]] = []
    for block in docx.Document(io.BytesIO(raw)).iter_inner_content():
        if isinstance(block, Table):
            blocks.extend((0, line) for line in _table_lines(block))
        elif text := block.text.strip():
            m = _DOCX_HEADING.match(block.style.name if block.style else "")
            blocks.append((int(m.group(1)) if m else 0, text))
    return blocks


def load_docx(raw: bytes) -> list[Section]:
    try:
        blocks = _docx_blocks(raw)
    except Exception as e:
        raise ValueError(f"not a valid docx: {type(e).__name__}: {e}") from e
    sections: list[Section] = []
    path: list[str] = []
    lines: list[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(Section(" > ".join(path), body))
        lines.clear()

    for level, text in blocks:
        if level == 0:
            lines.append(text)
            continue
        flush()
        del path[level - 1 :]
        path.extend([""] * (level - 1 - len(path)))
        path.append(text)
    flush()
    return sections


LOADERS: dict[str, Loader] = {
    ".txt": load_text,
    ".md": load_markdown,
    ".docx": load_docx,
}


def load_file(path: Path) -> list[Section]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFormat(f"no loader for {path.suffix or 'files without extension'}")
    return loader(path.read_bytes())
