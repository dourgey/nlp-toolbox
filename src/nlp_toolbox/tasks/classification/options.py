"""Defaults and validation for architecture and training parameters."""

import math
from pathlib import Path

from .data import CLASSICAL_MODELS


def _check(name, value, condition, description):
    if not condition:
        raise ValueError(f"params.{name} must be {description} (got {value!r})")


def _integer(name, value, minimum=1):
    _check(name, value, type(value) is int and value >= minimum, f"an integer of at least {minimum}")


def _positive_real(name, value):
    valid = type(value) in {float, int} and math.isfinite(value) and value > 0
    _check(name, value, valid, "a positive finite number")


def resolve_options(model, params):
    if model in CLASSICAL_MODELS:
        options = {"word_ngrams": 2, "min_df": 1}
        if model in {"logistic-regression", "linear-svm", "nb-svm"}:
            options["c"] = 1.0
        if model in {"naive-bayes", "bernoulli-nb", "nb-svm"}:
            options["alpha"] = 1.0
        if model == "knn":
            options["neighbors"] = 3
    else:
        options = {
            "epochs": 3,
            "batch_size": 8,
            "learning_rate": 2e-5 if model == "bert" else 0.003,
            "device": "cpu",
            "num_threads": 4,
            "max_tokens": 96,
        }
        if model == "bert":
            options["checkpoint"] = "google-bert/bert-base-multilingual-cased"
        else:
            options.update({
                "embedding_dim": 48, "hidden_size": 32, "filters": 32,
                "dropout": 0.0 if model == "fasttext" else 0.2,
                "min_count": 1, "vocab_size": 30000, "word2vec": None,
                "freeze_embeddings": False,
            })
        if model == "fasttext":
            options["word_ngrams"] = 2
        if model in {"textcnn", "char-cnn"}:
            options["kernels"] = [2, 3, 4]
        if model in {"textrnn", "attention"}:
            options.update({"cell": "lstm", "bidirectional": model == "attention"})
        if model == "dpcnn":
            options["blocks"] = 3
        if model == "han":
            options.update({"max_sentences": 12, "max_words": 32})
        if model == "self-attention":
            options["hops"] = 3
        if model == "transformer":
            options.update({"heads": 4, "layers": 2})

    unknown = params.keys() - options.keys()
    if unknown:
        raise ValueError(f"unknown params for {model}: {', '.join(sorted(map(str, unknown)))}")
    options.update(params)
    for name in options.keys() & {
        "word_ngrams", "min_df", "neighbors", "epochs", "batch_size", "num_threads", "max_tokens",
        "embedding_dim", "hidden_size", "filters", "min_count", "max_sentences", "max_words", "blocks",
        "hops", "heads", "layers",
    }:
        _integer(name, options[name])
    for name in options.keys() & {"alpha", "c", "learning_rate"}:
        _positive_real(name, options[name])
    for name in options.keys() & {"bidirectional", "freeze_embeddings"}:
        _check(name, options[name], type(options[name]) is bool, "true or false")
    if "vocab_size" in options:
        _integer("vocab_size", options["vocab_size"], minimum=2)
        dropout = options["dropout"]
        _check("dropout", dropout, type(dropout) in {int, float} and 0 <= dropout < 1, "in [0, 1)")
        vector_path = options["word2vec"]
        if vector_path is not None:
            _check("word2vec", vector_path, isinstance(vector_path, (str, Path)) and bool(str(vector_path).strip()), "a file path")
            options["word2vec"] = str(vector_path)
    if "kernels" in options:
        kernels = options["kernels"]
        _check("kernels", kernels, isinstance(kernels, (list, tuple)) and bool(kernels), "a non-empty list")
        for kernel in kernels:
            _integer("kernels", kernel)
    if "cell" in options:
        cell = options["cell"]
        _check("cell", cell, cell in ("rnn", "lstm", "gru"), "rnn, lstm, or gru")
    if "device" in options:
        device = options["device"]
        valid = isinstance(device, str) and (
            device in {"cpu", "auto", "cuda"} or device.startswith("cuda:") and device[5:].isdecimal()
        )
        _check("device", device, valid, "cpu, auto, cuda, or cuda:<index>")
    if model == "bert":
        checkpoint = options["checkpoint"]
        _check("checkpoint", checkpoint, isinstance(checkpoint, (str, Path)) and bool(str(checkpoint).strip()), "a checkpoint identifier or local path")
        options["checkpoint"] = str(checkpoint)
        _integer("max_tokens", options["max_tokens"], minimum=3)
    if model == "transformer" and options["embedding_dim"] % options["heads"]:
        raise ValueError("params.embedding_dim must be divisible by params.heads")
    return options
