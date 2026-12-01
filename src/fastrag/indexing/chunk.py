"""Chunking: one chunk, one thought.

A section that fits stays whole: in corpus, cutting book pages into parts lowered
hybrid found@10 from 74% to 68%. Only a section longer than max_chars is cut,
by words, with overlap so that a sentence on the cut is not lost.
"""

from fastrag.domain import Chunk, Document


def _windows(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    start = 0
    while start < len(words):
        end, size = start, 0
        while end < len(words) and size + len(words[end]) + (end > start) <= max_chars:
            size += len(words[end]) + (end > start)
            end += 1
        end = max(end, start + 1)
        out.append(" ".join(words[start:end]))
        if end == len(words):
            break
        back, kept = end, 0
        while back - 1 > start and kept + len(words[back - 1]) + 1 <= overlap_chars:
            back -= 1
            kept += len(words[back]) + 1
        start = back
    return out


def chunk_document(doc: Document, max_chars: int, overlap_chars: int) -> list[Chunk]:
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError("need max_chars >= 1 and 0 <= overlap_chars < max_chars")
    chunks: list[Chunk] = []
    for section in doc.sections:
        text = section.text.strip()
        if not text:
            continue
        parts = [text] if len(text) <= max_chars else _windows(text, max_chars, overlap_chars)
        for part in parts:
            chunks.append(
                Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, section.locator, part)
            )
    return chunks
