import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from nlp_toolbox.core import read_jsonl, write_jsonl
from nlp_toolbox.tasks.retrieval import evaluate_rankings, run
from nlp_toolbox.tasks.retrieval.index import RetrievalIndex, tokenize


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        examples = Path(__file__).resolve().parents[1] / "examples" / "retrieval"
        self.config = {"model": "bm25", "output_dir": str(self.root / "output"), "data": {
            "corpus": str(examples / "corpus.jsonl"),
            "queries": str(examples / "test_queries.jsonl"),
            "qrels": str(examples / "test_qrels.jsonl"),
        }}

    def test_bm25_bilingual_ranking_and_corpus_mismatch(self):
        self.assertEqual(tokenize("ＡＩ工具：Cold BREW!"), ["ai", "工", "具", "cold", "brew"])
        self.assertEqual(run("validate", self.config)["documents"], 16)
        run("index", self.config)
        result = run("predict", self.config)
        rows = read_jsonl(result["predictions"])
        self.assertEqual([row["hits"][0]["doc_id"] for row in rows], ["en-library", "zh-train"])
        self.assertEqual([hit["rank"] for hit in rows[0]["hits"]], list(range(1, 11)))
        self.assertAlmostEqual(run("evaluate", self.config)["recall@10"], 2 / 3)

        corpus = read_jsonl(self.config["data"]["corpus"])
        changed_corpus = self.root / "corpus.jsonl"
        self.config["data"]["corpus"] = str(changed_corpus)
        write_jsonl(changed_corpus, reversed(corpus))
        self.assertEqual(read_jsonl(run("predict", self.config)["predictions"]), rows)
        corpus[0]["text"] += " New text."
        write_jsonl(changed_corpus, corpus)
        with self.assertRaisesRegex(ValueError, "corpus_fingerprint.*rebuild"):
            run("predict", self.config)

    def test_index_requires_current_version(self):
        path = Path(run("index", self.config)["index"])
        with np.load(path, allow_pickle=False) as data:
            manifest, bm25 = json.loads(data["manifest"].item()), json.loads(data["bm25"].item())
        manifest["format_version"] += 1
        RetrievalIndex(manifest, bm25=bm25).save(path)
        with self.assertRaisesRegex(ValueError, "format version.*rebuild"):
            run("predict", self.config)

    def test_duplicate_split_texts_and_unknown_judgments(self):
        queries = self.root / "queries.jsonl"
        write_jsonl(queries, [{"id": "duplicate-text", "text": "how CAN I renew a library book i borrowed?  "}])
        self.config["data"]["train_queries"] = str(queries)
        with self.assertRaisesRegex(ValueError, "query texts overlap"):
            run("validate", self.config)
        qrels = self.root / "qrels.jsonl"
        write_jsonl(qrels, [{"query_id": "test-en-1", "doc_id": "missing", "relevance": 1}])
        del self.config["data"]["train_queries"]
        self.config["data"]["qrels"] = str(qrels)
        with self.assertRaisesRegex(ValueError, "unknown document"):
            run("validate", self.config)

    def test_graded_metrics_at_cutoff(self):
        hits = [{"doc_id": "weaker"}] + [{"doc_id": f"other-{i}"} for i in range(9)] + [{"doc_id": "better"}]
        rows = [{"query_id": "q", "hits": hits}, {"query_id": "unjudged", "hits": []}]
        metrics = evaluate_rankings(rows, {"q": {"better": 3, "weaker": 1}})
        self.assertEqual(metrics["recall@10"], 0.25)
        self.assertAlmostEqual(metrics["ndcg@10"], 0.5 / (7 + 1 / math.log2(3)))

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "requires the bert extra")
    def test_train_index_predict_evaluate_dense_with_local_checkpoint(self):
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast

        from nlp_toolbox.tasks.retrieval.dense import contrastive_loss

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        checkpoint = self.root / "pretrained"
        checkpoint.mkdir()
        vocab = checkpoint / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncoffee\ngarden\nbike\nbook\n火\n车\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab), model_max_length=32)
        tokenizer.save_pretrained(checkpoint)
        BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=24, max_position_embeddings=32)).save_pretrained(checkpoint)
        self.config.update(model="dual_encoder", model_params={"pretrained": str(checkpoint), "max_length": 24, "device": "cpu"},
                           training={"learning_rate": 0.001, "epochs": 1, "batch_size": 2})
        examples = Path(self.config["data"]["corpus"]).parent
        self.config["data"].update(train_queries=str(examples / "train_queries.jsonl"), train_qrels=str(examples / "train_qrels.jsonl"))

        run("index", self.config)
        trained = run("train", self.config)
        self.assertEqual(trained["positive_pairs"], 8)
        self.assertTrue(Path(trained["checkpoint"], "model.safetensors").is_file())
        with self.assertRaisesRegex(ValueError, "encoder_fingerprint.*rebuild"):
            run("predict", self.config)
        run("index", self.config)
        predictions = read_jsonl(run("predict", self.config)["predictions"])
        self.assertEqual(len(predictions), 2)
        for row in predictions:
            scores = [hit["score"] for hit in row["hits"]]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertTrue(all(math.isfinite(score) for score in scores))
        self.assertGreaterEqual(run("evaluate", self.config)["ndcg@10"], 0)
        self.config["model_params"]["query_prefix"] = "query: "
        with self.assertRaisesRegex(ValueError, "encoder_fingerprint.*rebuild"):
            run("evaluate", self.config)

        loss = contrastive_loss(torch.ones((1, 1)), torch.tensor([[0.0], [100.0], [0.0]]),
                                {"q": {"target", "other-positive"}}, [("q", "target")],
                                ["target", "other-positive", "negative"], 1.0)
        self.assertAlmostEqual(loss.item(), math.log(2))


if __name__ == "__main__":
    unittest.main()
