import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Stage = Literal["load", "normalize", "chunk"]


@dataclass(frozen=True, slots=True)
class DocumentError:
    path: str
    stage: Stage
    message: str


def write_report(errors: list[DocumentError], path: Path) -> None:
    path.write_text(
        json.dumps([asdict(e) for e in errors], ensure_ascii=False, indent=2), encoding="utf-8"
    )
