import re

# Models write "[S1]", but also "[S1, S2]", "[S1; S2]" and "[s1]".
LABEL_GROUP = re.compile(r"\[\s*([Ss]\d+(?:\s*[,;]\s*[Ss]\d+)*)\s*\]")
_SEPARATOR = re.compile(r"\s*[,;]\s*")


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
