from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ENCODER = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class DenseSettings:
    pretrained: str
    revision: str | None
    checkpoint: Path | None
    max_length: int
    query_prefix: str
    passage_prefix: str
    batch_size: int
    device: str

    @classmethod
    def parse(cls, params: Mapping) -> DenseSettings:
        pretrained = string(params, "pretrained", DEFAULT_ENCODER)
        revision = string(params, "revision", None)
        checkpoint = params.get("checkpoint")
        if checkpoint is not None and (not isinstance(checkpoint, (str, Path)) or not str(checkpoint).strip()):
            raise ValueError("model_params.checkpoint must be a directory path")
        use_e5_prefixes = "e5-" in pretrained.casefold()
        device = string(params, "device", "auto")
        if not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("model_params.device must be auto, cpu, cuda, or cuda:N")
        return cls(
            pretrained, revision, Path(checkpoint) if checkpoint is not None else None,
            positive_int(params, "max_length", 128),
            string(params, "query_prefix", "query: " if use_e5_prefixes else "", allow_empty=True),
            string(params, "passage_prefix", "passage: " if use_e5_prefixes else "", allow_empty=True),
            positive_int(params, "batch_size", 16), device,
        )


@dataclass(frozen=True)
class TrainingSettings:
    epochs: int
    batch_size: int
    learning_rate: float
    temperature: float
    negatives_per_query: int

    @classmethod
    def parse(cls, params: Mapping) -> TrainingSettings:
        return cls(
            positive_int(params, "epochs", 1), positive_int(params, "batch_size", 8),
            number(params, "learning_rate", 2e-5, minimum=0, exclusive=True),
            number(params, "temperature", 0.05, minimum=0, exclusive=True),
            positive_int(params, "negatives_per_query", 1),
        )


def mapping(config: Mapping, key: str) -> Mapping:
    value = config.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return value


def string(settings: Mapping, key: str, default: str | None, *, allow_empty: bool = False):
    value = settings.get(key, default)
    if value is None and default is None:
        return None
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{key} must be a string" if allow_empty else f"{key} must be a nonempty string")
    return value


def positive_int(settings: Mapping, key: str, default: int) -> int:
    value = settings.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def number(settings: Mapping, key: str, default: float, *, minimum: float, exclusive: bool = False) -> float:
    value = settings.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or (exclusive and value == minimum):
        raise ValueError(f"{key} must be {'greater than' if exclusive else 'at least'} {minimum}")
    return float(value)
