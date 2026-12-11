import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from nlp_toolbox.cli import execute
from nlp_toolbox.core import read_jsonl
from nlp_toolbox.tasks.representation.vectors import negative_ids
import torch


@pytest.mark.parametrize("name", ["bow", "tfidf", "hashing", "lsa", "plsa", "lda",
                                  "cbow", "skipgram", "glove", "doc2vec", "fasttext_subword"])
def test_transform_after_reload(name, tmp_path):
    if name in {"doc2vec", "fasttext_subword"}:
        pytest.importorskip("gensim")
    cfg = yaml.safe_load(Path(f"configs/representation/{name}.yaml").read_text())
    cfg.update(output_dir=str(tmp_path), epochs=2)
    execute("representation", "validate", cfg)
    result = execute("representation", "train", cfg)
    assert result["documents"] == len(read_jsonl(cfg["data"]["train"]))
    execute("representation", "predict", cfg)
    rows = read_jsonl(tmp_path / "predictions.jsonl")
    assert [r["id"] for r in rows] == [r["id"] for r in read_jsonl(cfg["data"]["predict"])]
    for row in rows:
        values = row.get("vector", row.get("values"))
        assert np.isfinite(values).all()
        if name in {"lda", "plsa"}:
            assert np.isclose(sum(values), 1)
    if name in {"cbow", "skipgram", "glove"}:
        exported = (tmp_path / "vectors.txt").read_text(encoding="utf-8").splitlines()
        assert len(exported) == int(exported[0].split()[0]) + 1
        assert len(exported[1].split()) == result["dimension"] + 1
    assert json.loads((tmp_path / "run-train.json").read_text())["data_sha256"]["train"]


def test_noise_sampler_excludes_true_word():
    labels = torch.tensor([0, 1, 2] * 5)
    noise = torch.tensor([0.01, 0.98, 0.01], dtype=torch.float64)
    assert not (negative_ids(labels, noise, 200) == labels[:, None]).any()
