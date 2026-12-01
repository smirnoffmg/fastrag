import re

_LABEL = re.compile(r"\[(S\d+)\]")


def check_citations(answer: str, labels: dict[str, str]) -> tuple[list[str], list[str]]:
    """Split cited labels into chunk ids the model was given and labels it made up."""
    valid: list[str] = []
    invalid: list[str] = []
    for label in dict.fromkeys(_LABEL.findall(answer)):
        if label in labels:
            valid.append(labels[label])
        else:
            invalid.append(label)
    return valid, invalid
