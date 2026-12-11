"""Train, evaluate and use a single-label text classifier."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from nlp_toolbox.core import atomic_file, write_json, write_jsonl

from .data import CLASSICAL_MODELS, check_labels, get_options, records_for, training_labels, validate_config
from .options import resolve_options


def _xy(rows):
    return [row["text"] for row in rows], [row["label"] for row in rows]


def _metrics(y_true, y_pred, labels):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    # Internal integer labels keep user-defined strings away from sklearn's report keys.
    label_ids = {label: index for index, label in enumerate(labels)}
    true = [label_ids[label] for label in y_true]
    predicted = [label_ids[label] for label in y_pred]
    ids = list(range(len(labels)))
    report = classification_report(true, predicted, labels=ids, output_dict=True, zero_division=0)
    return {
        "rows": len(true),
        "labels": labels,
        "accuracy": accuracy_score(true, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_label": {label: report[str(index)] for index, label in enumerate(labels)},
        "confusion_matrix": confusion_matrix(true, predicted, labels=ids).tolist(),
    }


def _validate(config, options):
    splits = {split: records_for(config, split) for split in config["data"]}
    result = {"model": config["model"], "splits": {split: len(rows) for split, rows in splits.items()}}
    if "train" in splits:
        labels = training_labels(splits["train"])
        for split in splits.keys() & {"valid", "test"}:
            check_labels(splits[split], labels, split)
        result["labels"] = labels
        if options.get("word2vec") and not Path(options["word2vec"]).is_file():
            raise ValueError(f"params.word2vec file does not exist: {options['word2vec']}")
    return result


def _train(config, options, output):
    model = config["model"]
    rows = records_for(config, "train")
    labels = training_labels(rows)
    texts, targets = _xy(rows)
    validation = None
    if "valid" in config["data"]:
        valid_rows = records_for(config, "valid")
        check_labels(valid_rows, labels, "valid")
        validation = _xy(valid_rows)
    seed = config.get("seed", 42)
    stats = {"model": model, "rows": len(rows), "labels": labels}
    if model in CLASSICAL_MODELS:
        from . import classical

        pipeline = classical.train(model, texts, targets, options, seed)
        artifact = "model.joblib"
    else:
        from . import neural

        pipeline, details = neural.train(model, texts, targets, labels, validation, options, seed)
        stats.update(details)
        artifact = "checkpoint" if model == "bert" else "model.pt"

    if validation is not None:
        valid_texts, valid_targets = validation
        stats["validation"] = _metrics(valid_targets, pipeline.predict(valid_texts), labels)
    destination = output / artifact
    if model == "bert":
        # A failed checkpoint write leaves the previously published files available.
        with TemporaryDirectory(dir=output) as directory:
            staged = Path(directory) / "staged"
            previous = Path(directory) / "previous"
            neural.save(pipeline, model, staged)
            if destination.exists():
                destination.rename(previous)
            try:
                staged.rename(destination)
            except OSError:
                if previous.exists():
                    previous.rename(destination)
                raise
    else:
        with atomic_file(destination, mode="wb") as stream:
            if model in CLASSICAL_MODELS:
                classical.save(pipeline, stream)
            else:
                neural.save(pipeline, model, stream)
    metadata = {"version": 1, "model": model, "labels": labels, "params": options, "artifact": artifact}
    write_json(output / "model.json", metadata)
    stats["artifact"] = str(destination)
    write_json(output / "training.json", stats)
    return stats


def _apply(action, config, options, output):
    split = "predict"
    if action == "evaluate":
        split = "test" if "test" in config["data"] else "valid"
    rows = records_for(config, split)
    with (output / "model.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("version") != 1 or metadata["model"] != config["model"]:
        raise ValueError("trained classification model does not match this configuration")
    model, labels = metadata["model"], metadata["labels"]
    artifact = output / metadata["artifact"]
    if action == "evaluate":
        check_labels(rows, labels, split)
    if model in CLASSICAL_MODELS:
        from . import classical

        pipeline = classical.load(artifact)
    else:
        from . import neural

        inference_params = {name: options[name] for name in ("device", "batch_size", "num_threads")}
        pipeline = neural.load(model, artifact, labels, metadata["params"] | inference_params)
    predicted = pipeline.predict([row["text"] for row in rows])
    if action == "evaluate":
        stats = _metrics([row["label"] for row in rows], predicted, labels)
        stats.update({"model": model, "split": split})
        write_json(output / "metrics.json", stats)
        return stats
    destination = output / "predictions.jsonl"
    write_jsonl(destination, ({"id": row["id"], "label": label} for row, label in zip(rows, predicted)))
    return {"model": model, "rows": len(rows), "predictions": str(destination)}


def run(action, config):
    validate_config(config)
    options = resolve_options(config["model"], get_options(config))
    if action == "validate":
        return _validate(config, options)
    output = Path(config["output_dir"])
    if action == "train":
        output.mkdir(parents=True, exist_ok=True)
        return _train(config, options, output)
    if action in {"evaluate", "predict"}:
        return _apply(action, config, options, output)
    raise ValueError(f"unknown classification action: {action}")
