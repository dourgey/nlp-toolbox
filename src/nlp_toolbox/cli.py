"""Command line and Python entry points."""
import argparse
import hashlib
import json
import sys
import time
from importlib import import_module, metadata
from pathlib import Path

import yaml
from filelock import FileLock, Timeout

from .core import write_json

ACTIONS = {
    "classification": ("validate", "train", "evaluate", "predict"),
    "ner": ("validate", "train", "evaluate", "predict"),
    "retrieval": ("validate", "train", "index", "evaluate", "predict"),
    "representation": ("validate", "train", "predict"),
}


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def execute(task, action, config):
    if task not in ACTIONS or action not in ACTIONS[task]:
        raise ValueError(f"unknown operation: {task} {action}")
    if not isinstance(config, dict) or not isinstance(config.get("model"), str):
        raise ValueError("config must contain a model name")
    if not isinstance(config.get("data"), dict):
        raise ValueError("config.data must be a mapping")
    handler = import_module(f"nlp_toolbox.tasks.{task}").run
    if action == "validate":
        return handler(action, config)
    if not config.get("output_dir"):
        raise ValueError("specify a separate output_dir for this experiment")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".run.lock"), timeout=0):
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = handler(action, config)
        record = {"task": task, "action": action, "config": config,
                  "elapsed_seconds": round(time.perf_counter() - started, 4)}
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            record["cuda_device"] = torch.cuda.get_device_name()
            record["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if action in {"train", "index"}:
            record["versions"] = {}
            for name in ("nlp-toolbox", "torch", "scikit-learn", "transformers", "numpy"):
                try:
                    record["versions"][name] = metadata.version(name)
                except metadata.PackageNotFoundError:
                    continue
            record["data_sha256"] = {
                key: fingerprint(Path(path)) for key, path in config["data"].items()
                if isinstance(path, str) and Path(path).is_file()
            }
        write_json(output / f"run-{action}.json", record)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nlp-toolbox")
    tasks = parser.add_subparsers(dest="task", required=True)
    for task, actions in ACTIONS.items():
        sub = tasks.add_parser(task)
        sub.add_argument("action", choices=actions)
        sub.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with args.config.open(encoding="utf-8-sig") as stream:
            result = execute(args.task, args.action, yaml.safe_load(stream))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, ImportError, Timeout, yaml.YAMLError) as exc:
        print(f"nlp-toolbox: {exc}", file=sys.stderr)
        return 1
    return 0
