from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from nlp_toolbox.core import atomic_file

INDEX_FORMAT = 1
BM25_TOKENIZER = "unicode-words-han-characters-v1"
_TOKENS = re.compile(
    r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
    r"|(?:(?![\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af])[^\W_])+"
)


def tokenize(text: str) -> list[str]:
    return _TOKENS.findall(unicodedata.normalize("NFKC", text).casefold())


def build_bm25(texts: list[str]) -> dict:
    postings: dict[str, list[list[int]]] = defaultdict(list)
    lengths = []
    for position, value in enumerate(texts):
        terms = tokenize(value)
        lengths.append(len(terms))
        for term, frequency in Counter(terms).items():
            postings[term].append([position, frequency])
    return {"postings": dict(postings), "lengths": lengths}


def bm25_scores(query: str, bm25: dict, k1: float, b: float) -> np.ndarray:
    lengths = np.asarray(bm25["lengths"])
    total = len(lengths)
    scores = np.zeros(total)
    average = lengths.mean() or 1.0
    normalization = k1 * (1 - b + b * lengths / average)
    for term in sorted(set(tokenize(query))):
        postings = bm25["postings"].get(term)
        if postings:
            positions, frequencies = np.asarray(postings).T
            idf = math.log1p((total - len(postings) + 0.5) / (len(postings) + 0.5))
            scores[positions] += idf * frequencies * (k1 + 1) / (frequencies + normalization[positions])
    return scores


@dataclass(frozen=True)
class RetrievalIndex:
    manifest: dict
    bm25: dict | None = None
    vectors: np.ndarray | None = None

    def save(self, path: Path) -> None:
        arrays = {"manifest": np.asarray(json.dumps(self.manifest, ensure_ascii=False))}
        if self.bm25 is not None:
            arrays["bm25"] = np.asarray(json.dumps(self.bm25, ensure_ascii=False))
        if self.vectors is not None:
            arrays["vectors"] = self.vectors
        with atomic_file(path, "wb") as handle:
            np.savez(handle, **arrays)

    @classmethod
    def load(cls, path: Path, expected: dict) -> RetrievalIndex:
        if not path.is_file():
            raise ValueError(f"index is missing at {path}; run retrieval index first")
        try:
            with np.load(path, allow_pickle=False) as artifact:
                manifest = json.loads(artifact["manifest"].item())
                if not isinstance(manifest, dict) or manifest.get("format_version") != INDEX_FORMAT:
                    raise ValueError("index format version is unsupported; rebuild the index")
                for key, value in expected.items():
                    if manifest.get(key) != value:
                        raise ValueError(f"index {key} differs from the active configuration; rebuild the index")
                size = len(expected["doc_ids"])
                if manifest["model"] == "bm25":
                    bm25 = json.loads(artifact["bm25"].item())
                    if len(bm25["lengths"]) != size:
                        raise ValueError("BM25 index size is invalid; rebuild the index")
                    return cls(manifest, bm25=bm25)
                vectors = artifact["vectors"]
                if vectors.shape != (size, expected["dimensions"]) or vectors.dtype != np.float32:
                    raise ValueError("dense index shape or dtype is invalid; rebuild the index")
                if not np.isfinite(vectors).all():
                    raise ValueError("dense index contains nonfinite values; rebuild the index")
                return cls(manifest, vectors=vectors)
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read index at {path}; rebuild the index") from exc
