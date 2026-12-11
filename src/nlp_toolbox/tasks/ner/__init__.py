"""Named entity recognition over Unicode character offsets."""

import json
from math import isfinite
from pathlib import Path

from nlp_toolbox.core import atomic_file, write_json, write_jsonl

from . import classical
from .data import bio_tags, entity_types, load_records, predictions, read_lexicon, score


SPAN_MODELS = {"global_pointer", "biaffine"}
BERT_MODELS = {"bert_token", "bert_crf", *SPAN_MODELS}
MODELS = {"dictionary", "hmm", "crf", "memm", "bilstm_crf", "lattice_lstm_crf", *BERT_MODELS}
ALIASES = {
    "bert": "bert_token",
    "bert_token_classification": "bert_token",
    "globalpointer": "global_pointer",
    "span_classifier": "biaffine",
    "lattice_lstm": "lattice_lstm_crf",
}
CLASSICAL = {"dictionary", "hmm"}
SPLITS = {"train", "valid", "test", "predict"}


def settings(config):
    model = config["model"].strip().lower().replace("-", "_")
    model = ALIASES.get(model, model)
    if model not in MODELS:
        raise ValueError(f"unknown NER model: {model}")
    nested = config.get("nested", model in SPAN_MODELS)
    if type(nested) is not bool:
        raise ValueError("nested must be a boolean")
    if "mode" in config:
        mode = config["mode"]
        if mode not in ("flat", "nested"):
            raise ValueError("mode must be flat or nested")
        if "nested" in config and nested != (mode == "nested"):
            raise ValueError("mode conflicts with nested")
        nested = mode == "nested"
    if nested and model not in SPAN_MODELS | {"dictionary"}:
        raise ValueError(f"{model} supports flat NER")
    return model, nested


def load_split(config, split, nested):
    path = config["data"].get(split)
    if not path:
        raise ValueError(f"specify data.{split}")
    return load_records(path, annotated=split != "predict", nested=nested)


def lexicon_entries(config, rows, model):
    entries = read_lexicon(config.get("lexicon_path"), typed=model == "dictionary")
    if model == "dictionary":
        return entries
    if "use_lexicon" in config and type(config["use_lexicon"]) is not bool:
        raise ValueError("use_lexicon must be a boolean")
    words = {word for word, _ in entries}
    if config.get("use_lexicon"):
        words.update(row["text"][entity["start"]:entity["end"]]
                     for row in rows for entity in row["entities"])
    return words


def validate_training(rows, model):
    if not any(row["text"] for row in rows):
        raise ValueError("training data requires at least one nonempty text")
    types = entity_types(rows)
    if model in SPAN_MODELS and not types:
        raise ValueError(f"{model} requires at least one annotated entity type")
    return types


def run(action, config):
    model, nested = settings(config)
    mode = "nested" if nested else "flat"
    base = {"model": model, "mode": mode}
    if action == "validate":
        sizes = {}
        for split in sorted(SPLITS.intersection(config["data"])):
            rows = load_split(config, split, nested)
            if split == "train":
                validate_training(rows, model)
            if "max_length" in config and model in BERT_MODELS:
                limit = config["max_length"]
                if type(limit) is not int or limit < 1:
                    raise ValueError("max_length must be a positive integer")
                if any(len(row["text"]) > limit for row in rows):
                    raise ValueError(f"data.{split} contains text exceeding max_length={limit}")
            sizes[split] = len(rows)
        if not sizes:
            raise ValueError("specify one of data.train, data.valid, data.test or data.predict")
        read_lexicon(config.get("lexicon_path"), typed=model == "dictionary")
        return {**base, "splits": sizes}

    output = Path(config["output_dir"])
    path = output / ("ner_model.json" if model in CLASSICAL else "ner_model.pt")
    if action == "train":
        rows = load_split(config, "train", nested)
        types = validate_training(rows, model)
        metadata = {**base, "types": types, "tags": bio_tags(types)}
        valid = load_split(config, "valid", nested) if "valid" in config["data"] else None
        metrics = None
        if model == "dictionary":
            entries = lexicon_entries(config, rows, model)
            metadata["state"] = classical.train_dictionary(rows, entries)
        elif model == "hmm":
            alpha = config.get("smoothing", 0.1)
            if type(alpha) not in (int, float) or not isfinite(alpha) or alpha <= 0:
                raise ValueError("smoothing must be a positive number")
            metadata["state"] = classical.train_hmm(rows, metadata["tags"], alpha)
        else:
            from . import neural

            state, metrics = neural.train(metadata, config, rows, valid, lexicon_entries(config, rows, model))
            with atomic_file(path, "wb") as stream:
                neural.torch.save({"metadata": metadata, "state": state}, stream)
        if model in CLASSICAL:
            if valid is not None:
                metrics = score(valid, predict_classical(metadata, valid))
            write_json(path, metadata)
        result = {**base, "train_count": len(rows), "entity_types": types, "checkpoint": str(path)}
        if metrics is not None:
            result["valid"] = metrics
        return result

    if action not in {"evaluate", "predict"}:
        raise ValueError(f"unknown NER action: {action}")
    split = config.get("split", "test") if action == "evaluate" else "predict"
    if split not in SPLITS - ({"predict"} if action == "evaluate" else set()):
        raise ValueError("evaluation split must be train, valid or test")
    rows = load_split(config, split, nested)
    if model in CLASSICAL:
        with path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        check_checkpoint(metadata, base)
        result = predict_classical(metadata, rows)
    else:
        from . import neural

        device = neural.device_for(config)
        if "num_threads" in config:
            neural.torch.set_num_threads(neural.integer(config, "num_threads", 1))
        checkpoint = neural.torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoint["metadata"]
        check_checkpoint(metadata, base)
        trained_model = neural.TaggingModel(metadata)
        trained_model.load_state_dict(checkpoint["state"])
        result = predictions(rows, neural.predict(
            trained_model.to(device), metadata, rows, device, neural.integer(config, "batch_size", 16)
        ))
    if action == "evaluate":
        report = {**base, "split": split, "count": len(rows), **score(rows, result)}
        write_json(output / "metrics.json", report)
        return report
    prediction_path = config.get("predictions_path", output / "predictions.jsonl")
    write_jsonl(prediction_path, result)
    return {**base, "count": len(result), "predictions": str(prediction_path)}


def check_checkpoint(metadata, expected):
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("trained NER checkpoint model or mode does not match this config")


def predict_classical(metadata, rows):
    if metadata["model"] == "dictionary":
        matches = classical.predict_dictionary(metadata["state"], rows, nested=metadata["mode"] == "nested")
    else:
        matches = classical.predict_hmm(metadata["state"], rows, metadata["tags"])
    return predictions(rows, matches)
