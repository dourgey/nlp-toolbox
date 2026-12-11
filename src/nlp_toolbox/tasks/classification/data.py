"""JSONL records and tokenization shared by the classification baselines."""

from pathlib import Path
import re

from nlp_toolbox.core import read_jsonl


CLASSICAL_MODELS = {
    "naive-bayes", "bernoulli-nb", "logistic-regression", "linear-svm", "knn", "nearest-centroid", "nb-svm",
}
NEURAL_MODELS = {
    "fasttext", "textcnn", "char-cnn", "textrnn", "attention", "self-attention",
    "rcnn", "dpcnn", "han", "transformer",
}
MODELS = CLASSICAL_MODELS | NEURAL_MODELS | {"bert"}
SPLITS = {"train", "valid", "test", "predict"}

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af"
_WORD = re.compile(rf"[{_CJK}]|(?:(?![{_CJK}])[^\W_])+(?:['’](?:(?![{_CJK}])[^\W_])+)*", re.UNICODE)
_SENTENCE = re.compile(r"[。！？!?；;\n]+|\.(?=\s|$)")


def tokenize(text):
    return _WORD.findall(text.lower())


def sentences(text):
    return [tokens for sentence in _SENTENCE.split(text) if (tokens := tokenize(sentence))]


def read_split(path, *, labeled):
    rows = read_jsonl(Path(path))
    if not rows:
        raise ValueError(f"{path}: expected at least one record")
    identifiers = set()
    for index, row in enumerate(rows, 1):
        for field in ("id", "text", "label") if labeled else ("id", "text"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{path}: record {index} requires a non-empty string {field!r}")
        if row["id"] in identifiers:
            raise ValueError(f"{path}: duplicate id {row['id']!r}")
        identifiers.add(row["id"])
    return rows


def records_for(config, split):
    try:
        path = config["data"][split]
    except KeyError as exc:
        raise ValueError(f"classification requires data.{split} for this action") from exc
    return read_split(path, labeled=split != "predict")


def training_labels(rows):
    labels = sorted({row["label"] for row in rows})
    if len(labels) < 2:
        raise ValueError("classification training requires at least two labels")
    return labels


def check_labels(rows, labels, split):
    unknown = sorted({row["label"] for row in rows} - set(labels))
    if unknown:
        raise ValueError(f"{split} contains labels absent from training: {', '.join(unknown)}")


def get_options(config):
    options = config.get("params", {})
    if not isinstance(options, dict):
        raise ValueError("classification params must be a mapping")
    return options


def validate_config(config):
    model = config.get("model")
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f"classification model must be one of: {', '.join(sorted(MODELS))}")
    data = config.get("data")
    if not isinstance(data, dict) or not data or data.keys() - SPLITS:
        raise ValueError("classification data must map train, valid, test, or predict to JSONL paths")
    for split, path in data.items():
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError(f"classification data.{split} must be a file path")
    output = config.get("output_dir")
    if not isinstance(output, (str, Path)) or not str(output).strip():
        raise ValueError("classification output_dir must be a directory path")
    seed = config.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("classification seed must be an integer between 0 and 4294967295")
    get_options(config)
