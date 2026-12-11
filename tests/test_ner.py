import pytest

from nlp_toolbox.core import read_jsonl, write_jsonl
from nlp_toolbox.tasks.ner import BERT_MODELS, run
from nlp_toolbox.tasks.ner.data import bio_to_spans, score


@pytest.fixture
def paths(tmp_path):
    return {
        "train": tmp_path / "train.jsonl",
        "test": tmp_path / "test.jsonl",
        "predict": tmp_path / "predict.jsonl",
    }


def make_dataset(paths, nested=False):
    entities = [
        {"start": 1, "end": 5, "type": "ORG"},
        {"start": 6, "end": 11, "type": "PER"},
    ]
    if nested:
        entities.extend((
            {"start": 1, "end": 3, "type": "LOC"},
            {"start": 1, "end": 3, "type": "REGION"},
        ))
    rows = [
        {"id": "example", "text": "📍北京大学 Alice", "entities": entities},
        {"id": 2, "text": "无", "entities": []},
        {"id": 3, "text": "", "entities": []},
    ]
    write_jsonl(paths["train"], rows)
    write_jsonl(paths["test"], rows)
    write_jsonl(paths["predict"], [{key: value for key, value in row.items() if key != "entities"} for row in rows])
    return rows


def test_dictionary_nested_unicode_round_trip(tmp_path, paths):
    expected = make_dataset(paths, nested=True)
    config = {"model": "dictionary", "mode": "nested", "data": paths, "output_dir": tmp_path / "run"}
    assert run("validate", config)["splits"] == {"predict": 3, "test": 3, "train": 3}
    run("train", config)
    assert run("evaluate", config)["f1"] == 1.0
    path = run("predict", config)["predictions"]
    predicted = read_jsonl(path)
    assert score(expected, predicted) == {
        "precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 4, "fp": 0, "fn": 0
    }
    assert predicted[0]["text"][1:3] == "北京"
    config["mode"] = "flat"
    with pytest.raises(ValueError, match="overlapping"):
        run("validate", config)


@pytest.mark.parametrize("model", ["hmm", "crf", "memm", "bilstm_crf", "lattice_lstm_crf", "bert_token",
                                    "bert_crf", "global_pointer", "biaffine"])
def test_ner_models_train_evaluate_and_predict(tmp_path, paths, model):
    if model in BERT_MODELS:
        pytest.importorskip("transformers")
    config = {
        "model": model,
        "data": paths,
        "output_dir": tmp_path / "run",
        "num_threads": 1,
        "epochs": 35,
        "learning_rate": 0.03,
        "dropout": 0,
        "bert_hidden_size": 16,
        "bert_layers": 1,
        "hidden_dim": 12,
        "max_length": 24,
        "pointer_head_size": 8,
        "span_projection_size": 8,
    }
    expected = make_dataset(paths, nested=model in {"global_pointer", "biaffine"})
    if model in {"bilstm_crf", "lattice_lstm_crf"}:
        lexicon = tmp_path / "words.tsv"
        lexicon.write_text("北京大学\tORG\n北京\tLOC\n大学\nAlice\tPER\n", encoding="utf-8")
        vectors = tmp_path / "vectors.txt"
        vectors.write_text("2 3\n北 0.1 0.2 0.3\n京 -0.5 0.2 0.1\n", encoding="utf-8")
        lexicon_vectors = tmp_path / "word-vectors.txt"
        lexicon_vectors.write_text("1 2\n北京大学 0.1 0.2\n", encoding="utf-8")
        config.update(lexicon_path=lexicon, word2vec_path=vectors, embedding_dim=3,
                      lexicon_word2vec_path=lexicon_vectors, lexicon_dim=2)
    run("train", config)
    evaluation = run("evaluate", config)
    assert evaluation["f1"] == 1.0
    predicted = read_jsonl(run("predict", config)["predictions"])
    assert score(expected, predicted)["f1"] == 1.0
    assert predicted[2] == {"id": 3, "text": "", "entities": []}


def test_lattice_word_cells_change_logits_and_receive_gradient(paths):
    from nlp_toolbox.tasks.ner.neural import Batcher, TaggingModel, encoder_metadata, torch

    torch.manual_seed(13)
    rows = [row for row in make_dataset(paths) if row["text"]]
    metadata = {"model": "lattice_lstm_crf", "tags": ["O", "B-ORG", "I-ORG"], "types": ["ORG"]}
    encoder_metadata(metadata, {"dropout": 0}, rows, ["北", "北京", "大学", "北京大学"])
    model = TaggingModel(metadata)
    inputs, mask, lattice, _ = Batcher(metadata, torch.device("cpu"))(rows, labeled=False)
    assert metadata["lexicon"] == ["北京", "北京大学", "大学"]
    assert lattice[0][1] == [(1, 3, 1), (1, 5, 2), (3, 5, 3)]
    matching_logits = model(inputs, mask, lattice)
    no_word_logits = model(inputs, mask, [(length, []) for length, _ in lattice])
    assert not torch.allclose(matching_logits[0], no_word_logits[0])
    assert torch.allclose(matching_logits[1], no_word_logits[1])
    matching_logits.square().sum().backward()
    assert (model.lexicon.weight.grad[1:].abs().sum(dim=1) > 0).all()


def test_ner_invalid_offsets_and_exact_micro_f1(tmp_path):
    rows = [{"id": "row", "text": "🐾猫咪", "entities": [{"start": 1, "end": 4, "type": "ANIMAL"}]}]
    train_path = tmp_path / "train.jsonl"
    write_jsonl(train_path, rows)
    with pytest.raises(ValueError, match="invalid half-open span"):
        run("validate", {"model": "hmm", "data": {"train": train_path}})
    gold = [{"id": "row", "entities": [{"start": 1, "end": 3, "type": "ANIMAL"}]}]
    wrong_type = [{"id": "row", "entities": [{"start": 1, "end": 3, "type": "PER"}]}]
    assert score(gold, wrong_type) == {"precision": 0, "recall": 0, "f1": 0, "tp": 0, "fp": 1, "fn": 1}
    assert bio_to_spans(["I-PER", "I-PER", "I-ORG", "O"]) == [(0, 2, "PER"), (2, 3, "ORG")]


def test_pretrained_wordpiece_offsets_after_checkpoint_reload(tmp_path, paths):
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from nlp_toolbox.tasks.ner.neural import Batcher, torch

    source = tmp_path / "pretrained"
    source.mkdir()
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "play", "##ing", "北", "京"]
    vocab_path = source / "vocab.txt"
    vocab_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_path)).save_pretrained(source)
    BertModel(BertConfig(vocab_size=len(tokens), hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=4, intermediate_size=32)).save_pretrained(source)
    text = "Playing 北京"
    row = {"id": "wordpiece", "text": text, "entities": [
        {"start": 0, "end": 7, "type": "VERB"}, {"start": 8, "end": 10, "type": "LOC"}
    ]}
    write_jsonl(paths["train"], [row])
    write_jsonl(paths["test"], [row])
    write_jsonl(paths["predict"], [{"id": "wordpiece", "text": text}])
    config = {"model": "bert_token", "data": paths, "output_dir": tmp_path / "experiment",
              "bert_pretrained": source, "epochs": 25, "learning_rate": 0.03, "dropout": 0, "num_threads": 1}
    checkpoint_path = run("train", config)["checkpoint"]
    source.rename(tmp_path / "moved")
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    batcher = Batcher(checkpoint["metadata"], torch.device("cpu"))
    encoded = batcher.inputs([text, "  "])
    assert encoded.ids[0].tolist() == [2, 5, 6, 7, 8, 3]
    assert encoded.alignment[0].tolist() == [1, 1, 1, 1, 2, 2, 2, 2, 3, 4]
    assert encoded.positions[0].tolist() == [1, 2, 3, 4, 1, 2, 3, 0, 1, 1]
    assert encoded.alignment[1, :2].tolist() == [0, 0]
    assert run("evaluate", config)["f1"] == 1.0
    assert read_jsonl(run("predict", config)["predictions"]) == [row]
