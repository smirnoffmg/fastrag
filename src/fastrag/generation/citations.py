import re

# Models write "[S1]", but also "[S1, S2]", "[S1; S2]" and "[s1]".
LABEL_GROUP = re.compile(r"\[\s*([Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*)\s*\]")
_SEPARATOR = re.compile(r"\s*[,;]\s*")
_LEADING_LABELS = re.compile(rf"^(?:\s*{LABEL_GROUP.pattern})+")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.!?…,;:])")


def labels_in(text: str) -> list[str]:
    return [
        label.upper() for group in LABEL_GROUP.findall(text) for label in _SEPARATOR.split(group)
    ]


def check_citations(answer: str, labels: dict[str, str]) -> tuple[list[str], list[str]]:
    """Split cited labels into chunk ids the model was given and labels it made up."""
    valid: list[str] = []
    invalid: list[str] = []
    for label in dict.fromkeys(labels_in(answer)):
        if label in labels:
            valid.append(labels[label])
        else:
            invalid.append(label)
    return valid, invalid


def _clean(text: str) -> str:
    return _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(LABEL_GROUP.sub("", text).split())).strip()


def sentence_labels(text: str) -> list[tuple[str, list[str]]]:
    """Sentences of an answer with the fragment labels that cite them.

    A label written after the full stop ("… недели. [S2]") belongs to the
    sentence before it, not to the next one.
    """
    out: list[tuple[str, list[str]]] = []
    for piece in _SENTENCE_END.split(text.strip()):
        lead = _LEADING_LABELS.match(piece)
        if lead and out:
            out[-1][1].extend(labels_in(lead.group(0)))
            piece = piece[lead.end() :]
        sentence = _clean(piece)
        labels = labels_in(piece)
        if sentence:
            out.append((sentence, labels))
        elif labels and out:
            out[-1][1].extend(labels)
    return out
