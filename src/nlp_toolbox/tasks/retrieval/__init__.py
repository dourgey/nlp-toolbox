"""BM25 and pretrained dual-encoder retrieval."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from nlp_toolbox.core import write_json, write_jsonl

from .data import corpus_fingerprint, load_data
from .index import BM25_TOKENIZER, INDEX_FORMAT, RetrievalIndex, bm25_scores, build_bm25
from .settings import DenseSettings, TrainingSettings, mapping, number, positive_int


_REQUIRED_DATA = {
    "validate": ("corpus",),
    "index": ("corpus",),
    "predict": ("corpus", "queries"),
    "evaluate": ("corpus", "queries", "qrels"),
    "train": ("corpus", "train_queries", "train_qrels"),
}


def _dcg(grades: list[int], max_grade: int) -> float:
    # Normalize gains by 2**max_grade to keep large relevance grades finite.
    offset = 2.0 ** max(-1075, -max_grade)
    return sum(
        (2.0 ** max(-1075, grade - max_grade) - offset) / math.log2(rank + 2)
        for rank, grade in enumerate(grades)
    )


def evaluate_rankings(rankings: list[dict], qrels: dict[str, dict[str, int]], k: int = 10) -> dict:
    recalls = []
    ndcgs = []
    for row in rankings:
        judgments = qrels.get(row["query_id"], {})
        ideal_grades = sorted((grade for grade in judgments.values() if grade > 0), reverse=True)
        if ideal_grades:
            retrieved_grades = [judgments.get(hit["doc_id"], 0) for hit in row["hits"][:k]]
            recalls.append(sum(grade > 0 for grade in retrieved_grades) / len(ideal_grades))
            max_grade = ideal_grades[0]
            ndcgs.append(_dcg(retrieved_grades, max_grade) / _dcg(ideal_grades[:k], max_grade))
        else:
            recalls.append(0.0)
            ndcgs.append(0.0)
    return {f"recall@{k}": sum(recalls) / len(rankings), f"ndcg@{k}": sum(ndcgs) / len(rankings),
            "num_queries": len(rankings), "queries_with_relevant_docs": sum(any(grade > 0 for grade in grades.values()) for grades in qrels.values())}


def _rank(queries: dict[str, str], doc_ids: list[str], scores, top_k: int) -> list[dict]:
    rows = []
    for query_id, query_scores in zip(queries, scores):
        positions = np.argsort(-query_scores, kind="stable")[:top_k]
        rows.append({"query_id": query_id, "hits": [
            {"doc_id": doc_ids[position], "score": float(query_scores[position]), "rank": rank}
            for rank, position in enumerate(positions, 1)
        ]})
    return rows


def run(action: str, config: Mapping) -> dict:
    if action not in _REQUIRED_DATA:
        raise ValueError(f"unknown retrieval action {action!r}")
    model = config.get("model")
    if model not in ("bm25", "dual_encoder"):
        raise ValueError("retrieval model must be bm25 or dual_encoder")
    if action == "train" and model == "bm25":
        raise ValueError("BM25 builds corpus statistics with retrieval index")
    params = mapping(config, "model_params")
    top_k = positive_int(config, "top_k", 10)
    seed = config.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    if model == "bm25":
        k1 = number(params, "k1", 1.2, minimum=0, exclusive=True)
        b = number(params, "b", 0.75, minimum=0)
        if b > 1:
            raise ValueError("model_params.b must be at most 1")
    else:
        settings = DenseSettings.parse(params)
        training = TrainingSettings.parse(mapping(config, "training"))
    data = load_data(mapping(config, "data"), _REQUIRED_DATA[action])
    if action == "validate":
        return {
            "model": model, "documents": len(data.corpus), "queries": len(data.queries),
            "judgments": sum(map(len, data.qrels.values())), "train_queries": len(data.train_queries),
            "train_judgments": sum(map(len, data.train_qrels.values())),
        }

    output_dir = Path(config["output_dir"])
    if model == "dual_encoder":
        from .dense import DenseEncoder, checkpoint_source, torch, train_encoder

        source, revision = checkpoint_source(settings, output_dir, train=action == "train")
        torch.manual_seed(seed)
        encoder = DenseEncoder(settings, source, revision)
        if action == "train":
            return train_encoder(encoder, training, data, output_dir, seed)

    index_path = output_dir / "index.npz"
    doc_ids = list(data.corpus)
    manifest = {
        "format_version": INDEX_FORMAT, "model": model, "doc_ids": doc_ids,
        "corpus_fingerprint": corpus_fingerprint(data.corpus),
    }
    if model == "bm25":
        manifest.update(tokenizer=BM25_TOKENIZER, k1=k1, b=b)
    else:
        manifest.update(encoder_fingerprint=encoder.fingerprint(), dimensions=encoder.dimensions)

    if action == "index":
        texts = list(data.corpus.values())
        if model == "bm25":
            index = RetrievalIndex(manifest, bm25=build_bm25(texts))
        else:
            index = RetrievalIndex(manifest, vectors=encoder.embed(texts, query=False))
        index.save(index_path)
        return {"index": str(index_path), "documents": len(texts), "model": model}

    index = RetrievalIndex.load(index_path, manifest)
    if model == "bm25":
        scores = (bm25_scores(query, index.bm25, k1, b) for query in data.queries.values())
    else:
        query_vectors = encoder.embed(list(data.queries.values()), query=True)
        scores = (index.vectors @ query_vector for query_vector in query_vectors)
    if action == "evaluate":
        metrics = evaluate_rankings(_rank(data.queries, doc_ids, scores, 10), data.qrels)
        write_json(output_dir / "metrics.json", metrics)
        return metrics
    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, _rank(data.queries, doc_ids, scores, top_k))
    return {"predictions": str(predictions), "queries": len(data.queries), "top_k": min(top_k, len(doc_ids))}
