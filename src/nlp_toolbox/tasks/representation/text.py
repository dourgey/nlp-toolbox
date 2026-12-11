import re
from collections import Counter

from nlp_toolbox.core import read_jsonl


def tokenize(text):
    """Chinese characters, lowercase words and punctuation; preserve word boundaries."""
    return re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+|[^\w\s]", text.lower())


def documents(path):
    rows = read_jsonl(path)
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError(f"{path}:{index}: id must be a unique nonempty string")
        seen.add(row["id"])
        if not isinstance(row.get("text"), str) or not tokenize(row["text"]):
            raise ValueError(f"{path}:{index}: expected nonempty tokenizable text")
    if not rows:
        raise ValueError(f"{path}: empty corpus")
    return rows


def vocabulary(sentences, min_count):
    counts = Counter(token for sentence in sentences for token in sentence)
    words = sorted((w for w in counts if counts[w] >= min_count),
                   key=lambda w: (-counts[w], w))
    if len(words) < 2:
        raise ValueError("need at least two vocabulary entries; check corpus and min_count")
    return words, [counts[w] for w in words]
