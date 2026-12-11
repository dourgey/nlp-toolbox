import json

import pytest
import yaml

from nlp_toolbox.cli import main
from nlp_toolbox.core import atomic_file, read_jsonl, write_jsonl


def test_train_reload_on_users_new_labels(tmp_path, capsys):
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    pred = tmp_path / "predict.jsonl"
    write_jsonl(train, [
        {"id": str(i), "text": text, "label": label}
        for i, (text, label) in enumerate([
            ("bake fresh bread", "烘焙"), ("bread in oven", "烘焙"),
            ("keyboard input", "键盘"), ("type on keyboard", "键盘")])
    ])
    write_jsonl(test, [{"id": "t", "text": "keyboard", "label": "键盘"}])
    write_jsonl(pred, [{"id": "new", "text": "fresh bread"}])
    output = tmp_path / "run"
    config = tmp_path / "user.yaml"
    config.write_text(yaml.safe_dump({
        "model": "logistic-regression", "output_dir": str(output),
        "data": {"train": str(train), "test": str(test), "predict": str(pred)},
    }), encoding="utf-8")
    for action in ("validate", "train", "evaluate", "predict"):
        assert main(["classification", action, "--config", str(config)]) == 0
        assert isinstance(json.loads(capsys.readouterr().out), dict)
    assert read_jsonl(output / "predictions.jsonl") == [{"id": "new", "label": "烘焙"}]
    record = json.loads((output / "run-train.json").read_text(encoding="utf-8"))
    assert len(record["data_sha256"]["train"]) == 64


def test_atomic_writes_preserve_previous_file(tmp_path):
    path = tmp_path / "existing"
    path.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError):
        with atomic_file(path) as stream:
            stream.write("incomplete")
            raise ValueError("training interrupted")
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_pretrained_frozen_encoder(tmp_path):
    transformers = pytest.importorskip("transformers")
    checkpoint = tmp_path / "tiny"
    checkpoint.mkdir()
    vocab = checkpoint / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nparcel\n", encoding="utf-8")
    transformers.BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(checkpoint)
    transformers.BertModel(transformers.BertConfig(vocab_size=6, hidden_size=8,
        num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)).save_pretrained(checkpoint)
    config = tmp_path / "model.yaml"
    output = tmp_path / "vectors"
    cfg = {"model": "bert_frozen", "checkpoint": str(checkpoint), "output_dir": str(output),
           "data": {"predict": "examples/representation/predict.jsonl"}}
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["representation", "predict", "--config", str(config)]) == 0
    assert len(read_jsonl(output / "predictions.jsonl")[0]["vector"]) == 8
