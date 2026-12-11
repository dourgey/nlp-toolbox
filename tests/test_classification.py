import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from nlp_toolbox.cli import execute
from nlp_toolbox.core import read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]


class ClassificationTest(unittest.TestCase):
    def config(self, name, directory):
        path = ROOT / "configs" / "classification" / f"{name}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["data"] = {split: str(ROOT / value) for split, value in config["data"].items()}
        config["output_dir"] = str(Path(directory) / name)
        if config.get("params", {}).get("word2vec"):
            config["params"]["word2vec"] = str(ROOT / config["params"]["word2vec"])
        return config

    def assert_workflow(self, config):
        validated = execute("classification", "validate", config)
        self.assertEqual(validated["splits"], {"train": 24, "valid": 6, "test": 6, "predict": 3})
        report = execute("classification", "train", config)
        self.assertTrue(Path(report["artifact"]).exists())
        score = execute("classification", "evaluate", config)
        self.assertEqual(score["split"], "test")
        self.assertEqual(score["rows"], 6)
        self.assertEqual(sum(map(sum, score["confusion_matrix"])), 6)
        predictions = execute("classification", "predict", config)
        rows = read_jsonl(predictions["predictions"])
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in read_jsonl(config["data"]["predict"])])
        self.assertTrue(all(row["label"] in validated["labels"] for row in rows))
        return report, score

    def test_packaged_classical_and_neural_configs(self):
        with TemporaryDirectory() as directory:
            for config_path in sorted((ROOT / "configs" / "classification").glob("*.yaml")):
                name = config_path.stem
                if name == "bert":
                    continue
                with self.subTest(model=name):
                    config = self.config(name, directory)
                    if "epochs" in config.get("params", {}):
                        config["params"]["epochs"] = 1
                    report, score = self.assert_workflow(config)
                    if name.startswith("logistic-regression"):
                        self.assertGreaterEqual(score["accuracy"], 2 / 3)
                    if name == "textcnn-word2vec":
                        self.assertEqual(report["word2vec_matches"], 18)

    def test_validation_catches_duplicate_ids_and_unknown_labels(self):
        with TemporaryDirectory() as directory:
            config = self.config("logistic-regression-zh", directory)
            data = Path(directory) / "valid.jsonl"
            config["data"]["valid"] = str(data)
            example = {"id": "1", "text": "花园", "label": "园艺"}
            write_jsonl(data, [example, example])
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                execute("classification", "validate", config)
            write_jsonl(data, [example])
            with self.assertRaisesRegex(ValueError, "absent from training"):
                execute("classification", "train", config)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "install the bert extra")
    def test_fine_tunes_and_reloads_local_bert(self):
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

        with TemporaryDirectory() as directory:
            config = self.config("bert", directory)
            checkpoint = Path(directory) / "pretrained"
            checkpoint.mkdir()
            tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "球", "队", "面", "包", "软", "件"]
            vocabulary = checkpoint / "vocab.txt"
            vocabulary.write_text("\n".join(tokens) + "\n", encoding="utf-8")
            BertTokenizer(str(vocabulary)).save_pretrained(checkpoint)
            BertForSequenceClassification(BertConfig(
                vocab_size=len(tokens), hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                intermediate_size=24, max_position_embeddings=32,
            )).save_pretrained(checkpoint)
            config["params"].update({"checkpoint": str(checkpoint), "epochs": 1, "max_tokens": 24})
            self.assert_workflow(config)
