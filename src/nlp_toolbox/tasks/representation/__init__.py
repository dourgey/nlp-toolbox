"""Corpus representations. Run training on a corpus, then transform new documents."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline

from nlp_toolbox.core import atomic_file, write_json, write_jsonl
from .text import documents, tokenize, vocabulary
from .topics import PLSA
from .vectors import fit_vectors, positive_int

SPARSE = {"bow", "tfidf", "hashing", "lsa", "lda", "plsa"}
EMBEDDINGS = {"skipgram", "cbow", "glove", "fasttext_subword", "doc2vec"}


def sparse_model(cfg):
    name = cfg["model"]
    options = {"tokenizer": tokenize, "token_pattern": None, "lowercase": False,
               "ngram_range": (1, positive_int(cfg, "ngram_max", 1))}
    if name == "hashing":
        return HashingVectorizer(**options, n_features=positive_int(cfg, "dimension", 256))
    vectorizer = (TfidfVectorizer if name in {"tfidf", "lsa"} else CountVectorizer)(**options)
    dim = positive_int(cfg, "dimension", 4)
    seed = cfg.get("seed", 42)
    if name == "lsa":
        return make_pipeline(vectorizer, TruncatedSVD(n_components=dim, random_state=seed))
    if name == "lda":
        return make_pipeline(vectorizer, LatentDirichletAllocation(n_components=dim, random_state=seed))
    if name == "plsa":
        return make_pipeline(vectorizer, PLSA(dim, positive_int(cfg, "epochs", 20), seed))
    return vectorizer


def train(rows, cfg, out):
    name = cfg["model"]
    texts = [r["text"] for r in rows]
    stats = {"model": name, "documents": len(rows)}
    if name in SPARSE:
        encoder = sparse_model(cfg)
        matrix = encoder.fit_transform(texts)
        with atomic_file(out / "encoder.joblib", "wb") as stream:
            joblib.dump(encoder, stream)
        stats["dimension"] = matrix.shape[1]
    else:
        sentences = [tokenize(t) for t in texts]
        min_count = positive_int(cfg, "min_count", 1)
        words, counts = vocabulary(sentences, min_count)
        if name in {"fasttext_subword", "doc2vec"}:
            try:
                from gensim.models import Doc2Vec, FastText
                from gensim.models.doc2vec import TaggedDocument
            except ImportError as exc:
                raise ImportError("install the optional extra nlp-toolbox[vectors]") from exc
            options = dict(vector_size=positive_int(cfg, "dimension", 48),
                           min_count=min_count, window=positive_int(cfg, "window", 3),
                           epochs=positive_int(cfg, "epochs", 10), seed=cfg.get("seed", 42), workers=1)
            if name == "doc2vec":
                encoder = Doc2Vec(documents=[TaggedDocument(s, [r["id"]]) for s, r in zip(sentences, rows)], **options)
            else:
                encoder = FastText(sentences=sentences, sg=1, bucket=positive_int(cfg, "bucket", 20000), **options)
            with atomic_file(out / "encoder.joblib", "wb") as stream:
                joblib.dump(encoder, stream)
            words = encoder.wv.index_to_key
            vectors = encoder.wv.vectors
        else:
            ids = {w: i for i, w in enumerate(words)}
            encoded = [[ids[w] for w in s if w in ids] for s in sentences]
            vectors, losses = fit_vectors(encoded, counts, cfg)
            stats["epoch_loss"] = losses
        with atomic_file(out / "vectors.txt") as stream:
            stream.write(f"{len(words)} {vectors.shape[1]}\n")
            for word, vector in zip(words, vectors):
                stream.write(word + " " + " ".join(f"{x:.8g}" for x in vector) + "\n")
        stats.update(vocabulary=len(words), dimension=int(vectors.shape[1]))
    write_json(out / "representation.json", stats)
    return stats


def predict(rows, cfg, out):
    name = cfg["model"]
    info = json.loads((out / "representation.json").read_text(encoding="utf-8"))
    if name != info["model"]:
        raise ValueError("output_dir contains a different representation model")
    texts = [r["text"] for r in rows]
    if name in SPARSE:
        matrix = joblib.load(out / "encoder.joblib").transform(texts)
        if hasattr(matrix, "tocsr"):
            matrix = matrix.tocsr()
            values = [{"indices": row.indices.tolist(), "values": row.data.tolist(),
                       "dimension": matrix.shape[1]} for row in matrix]
        else:
            values = [{"vector": row.tolist()} for row in matrix]
    elif name in {"doc2vec", "fasttext_subword"}:
        encoder = joblib.load(out / "encoder.joblib")
        values = []
        for text in texts:
            tokens = tokenize(text)
            v = (encoder.infer_vector(tokens) if name == "doc2vec"
                 else np.mean([encoder.wv[t] for t in tokens], axis=0))
            values.append({"vector": v.tolist()})
    else:
        lookup = {}
        with (out / "vectors.txt").open(encoding="utf-8") as stream:
            next(stream)
            for line in stream:
                word, raw = line.split(" ", 1)
                lookup[word] = np.fromstring(raw, sep=" ")
        values = []
        for text in texts:
            tokens = tokenize(text)
            known = [lookup[t] for t in tokens if t in lookup]
            avg = np.mean(known, axis=0) if known else np.zeros(info["dimension"])
            values.append({"vector": avg.tolist(), "coverage": len(known) / len(tokens)})
    write_jsonl(out / "predictions.jsonl", ({"id": r["id"], **v} for r, v in zip(rows, values)))
    return {"documents": len(rows), "predictions": str(out / "predictions.jsonl")}


def run(action, config):
    if config["model"] == "bert_frozen":
        from .contextual import encode
        return encode(action, config)
    if config["model"] not in SPARSE | EMBEDDINGS:
        raise ValueError(f"unknown representation model: {config['model']}")
    data = config["data"]
    if action == "validate":
        if not data.get("train"):
            raise ValueError("data.train is required")
        return {key: len(documents(data[key])) for key in ("train", "predict") if key in data}
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if action == "train":
        return train(documents(data["train"]), config, out)
    if action == "predict":
        return predict(documents(data["predict"]), config, out)
    raise ValueError(f"unknown action: {action}")
