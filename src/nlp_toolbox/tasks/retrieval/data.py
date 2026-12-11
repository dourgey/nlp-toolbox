from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from nlp_toolbox.core import read_jsonl


@dataclass(frozen=True)
class RetrievalData:
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    train_queries: dict[str, str]
    train_qrels: dict[str, dict[str, int]]


def _rows(data: Mapping, key: str):
    if key not in data:
        return []
    if not isinstance(data[key], (str, Path)) or not str(data[key]).strip():
        raise ValueError(f"data.{key} must be a JSONL path")
    return read_jsonl(Path(data[key]))


def _read_texts(data: Mapping, key: str) -> dict[str, str]:
    records: dict[str, str] = {}
    for line, row in enumerate(_rows(data, key), 1):
        identifier, value = row.get("id"), row.get("text")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"data.{key} row {line} needs a nonempty string id")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"data.{key} row {line} needs nonempty text")
        if identifier in records:
            raise ValueError(f"data.{key} row {line} repeats id {identifier!r}")
        records[identifier] = value
    return dict(sorted(records.items()))


def _read_qrels(
    data: Mapping, key: str, queries: dict[str, str], corpus: dict[str, str]
) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for line, row in enumerate(_rows(data, key), 1):
        query_id, doc_id = row.get("query_id"), row.get("doc_id")
        relevance = row.get("relevance")
        if not isinstance(query_id, str) or query_id not in queries:
            raise ValueError(f"data.{key} row {line} refers to unknown query {query_id!r}")
        if not isinstance(doc_id, str) or doc_id not in corpus:
            raise ValueError(f"data.{key} row {line} refers to unknown document {doc_id!r}")
        if type(relevance) is not int or relevance < 0:
            raise ValueError(f"data.{key} row {line} needs a nonnegative integer relevance")
        if doc_id in qrels[query_id]:
            raise ValueError(f"data.{key} row {line} repeats judgment for {query_id!r}, {doc_id!r}")
        qrels[query_id][doc_id] = relevance
    return dict(qrels)


def _normalized_query_texts(queries: dict[str, str]) -> set[str]:
    return {" ".join(unicodedata.normalize("NFKC", text).casefold().split()) for text in queries.values()}


def load_data(data: Mapping, required: tuple[str, ...]) -> RetrievalData:
    for key in required:
        if key not in data:
            raise ValueError(f"retrieval requires data.{key}")
    corpus = _read_texts(data, "corpus")
    queries = _read_texts(data, "queries")
    train_queries = _read_texts(data, "train_queries")
    shared_query_ids = queries.keys() & train_queries.keys()
    if shared_query_ids:
        raise ValueError(f"training and held-out query IDs overlap: {sorted(shared_query_ids)}")
    shared_query_texts = _normalized_query_texts(queries) & _normalized_query_texts(train_queries)
    if shared_query_texts:
        raise ValueError("training and held-out query texts overlap")
    qrels = _read_qrels(data, "qrels", queries, corpus)
    train_qrels = _read_qrels(data, "train_qrels", train_queries, corpus)
    records = RetrievalData(corpus, queries, qrels, train_queries, train_qrels)
    for key in required:
        if not getattr(records, key):
            raise ValueError(f"data.{key} is empty")
    return records


def corpus_fingerprint(corpus: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for identifier, value in sorted(corpus.items()):
        digest.update(json.dumps([identifier, value], ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
