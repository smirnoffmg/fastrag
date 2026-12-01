"""Format loaders, chosen by file extension.

A new format is a new function in LOADERS; nothing else in the indexer changes.
"""

import re
from collections.abc import Callable
from pathlib import Path

from fastrag.domain import Section


class UnsupportedFormat(ValueError):
    pass


Loader = Callable[[bytes], list[Section]]

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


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

    for line in raw.decode("utf-8").splitlines():
        m = _HEADING.match(line)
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


LOADERS: dict[str, Loader] = {
    ".txt": load_text,
    ".md": load_markdown,
}


def load_file(path: Path) -> list[Section]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFormat(f"no loader for {path.suffix or 'files without extension'}")
    return loader(path.read_bytes())
