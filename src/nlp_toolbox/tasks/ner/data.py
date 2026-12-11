"""Character-level NER records, BIO conversion and span metrics."""

from collections import Counter
from pathlib import Path

from nlp_toolbox.core import read_jsonl


def load_records(path, *, annotated, nested):
    records = []
    ids = set()
    for line_no, row in enumerate(read_jsonl(path), 1):
        location = f"{path}:{line_no}"
        if not isinstance(row, dict):
            raise ValueError(f"{location} must contain an object")
        uid, text = row.get("id"), row.get("text")
        if type(uid) not in (str, int) or uid == "":
            raise ValueError(f"{location} requires a nonempty string or integer id")
        if uid in ids:
            raise ValueError(f"{location} repeats id {uid!r}")
        ids.add(uid)
        if not isinstance(text, str):
            raise ValueError(f"{location} requires a text string")
        record = {"id": uid, "text": text}
        if annotated or "entities" in row:
            entities = row.get("entities")
            if not isinstance(entities, list):
                raise ValueError(f"{location} requires an entities array")
            spans = set()
            for entity in entities:
                if not isinstance(entity, dict):
                    raise ValueError(f"{location} entities must be objects")
                start, end, label = entity.get("start"), entity.get("end"), entity.get("type")
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                    raise ValueError(f"{location} has an invalid half-open span ({start}, {end})")
                if not isinstance(label, str) or not label.strip():
                    raise ValueError(f"{location} requires a nonempty entity type")
                span = (start, end, label)
                if span in spans:
                    raise ValueError(f"{location} has a duplicate entity {span!r}")
                spans.add(span)
            sorted_spans = sorted(spans)
            if not nested and any(a[1] > b[0] for a, b in zip(sorted_spans, sorted_spans[1:])):
                raise ValueError(f"{location} has overlapping entities in flat mode")
            record["entities"] = [span_object(span) for span in sorted_spans]
        records.append(record)
    return records


def span_object(span):
    start, end, label = span
    return {"start": start, "end": end, "type": label}


def nonoverlapping(ranked_spans):
    chosen = []
    occupied = set()
    for span in ranked_spans:
        positions = range(span[0], span[1])
        if occupied.isdisjoint(positions):
            chosen.append(span)
            occupied.update(positions)
    return chosen


def entity_types(records):
    return sorted({entity["type"] for row in records for entity in row["entities"]})


def bio_tags(types):
    return ["O", *(f"{prefix}-{label}" for label in types for prefix in ("B", "I"))]


def spans_to_bio(row):
    tags = ["O"] * len(row["text"])
    for entity in row["entities"]:
        start, end, label = entity["start"], entity["end"], entity["type"]
        tags[start:end] = [f"B-{label}"] + [f"I-{label}"] * (end - start - 1)
    return tags


def bio_to_spans(tags):
    spans = []
    start = None
    label = None
    for position, tag in enumerate([*tags, "O"]):
        prefix, _, current = tag.partition("-")
        if prefix == "I" and current == label:
            continue
        if start is not None:
            spans.append((start, position, label))
            start, label = None, None
        if prefix in {"B", "I"}:
            start, label = position, current
    return spans


def bio_constraints(tags):
    allowed_start = [not tag.startswith("I-") for tag in tags]
    allowed_steps = [
        [
            not current.startswith("I-") or previous in {"B-" + current[2:], current}
            for current in tags
        ]
        for previous in tags
    ]
    return allowed_start, allowed_steps


def predictions(records, groups):
    return [
        {"id": row["id"], "text": row["text"], "entities": [span_object(span) for span in sorted(spans)]}
        for row, spans in zip(records, groups, strict=True)
    ]


def score(gold, predicted):
    def entities(rows):
        return {
            (row["id"], entity["start"], entity["end"], entity["type"])
            for row in rows
            for entity in row["entities"]
        }

    expected, actual = entities(gold), entities(predicted)
    tp = len(expected & actual)
    fp = len(actual - expected)
    fn = len(expected - actual)
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def vocab(records, minimum_count=1):
    counts = Counter(char for row in records for char in row["text"])
    return ["<PAD>", "<UNK>"] + sorted(char for char, count in counts.items() if count >= minimum_count)


def read_lexicon(path, *, typed=False):
    if path is None:
        return []
    entries = set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            word, _, label = line.partition("\t")
            if not word.strip() or (typed and not label.strip()):
                raise ValueError(f"{path}:{number} requires a word" + (" and tab-separated type" if typed else ""))
            entries.add((word, label))
    return sorted(entries)


class Trie:
    def __init__(self, entries):
        self.root = {}
        for word, value in entries:
            node = self.root
            for char in word:
                node = node.setdefault(char, {})
            node.setdefault(None, []).append(value)

    def matches(self, text):
        for start in range(len(text)):
            node = self.root
            for end in range(start, len(text)):
                node = node.get(text[end])
                if node is None:
                    break
                for value in node.get(None, ()):
                    yield start, end + 1, value
