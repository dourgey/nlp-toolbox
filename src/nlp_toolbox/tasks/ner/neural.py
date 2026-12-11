"""Trainable sequence and span models with character-aligned inputs."""

import random
from math import isfinite
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.nn.utils.rnn import pad_sequence

from nlp_toolbox.training import step

from . import BERT_MODELS, SPAN_MODELS
from .classical import character_features
from .data import Trie, bio_constraints, bio_to_spans, nonoverlapping, predictions, score, spans_to_bio, vocab
from .lattice import LatticeBiLSTM


FEATURE_MODELS = {"crf", "memm"}
RECURRENT_MODELS = {"bilstm_crf", "lattice_lstm_crf"}


class LinearChainCRF(nn.Module):
    def __init__(self, tags):
        super().__init__()
        size = len(tags)
        self.start = nn.Parameter(torch.zeros(size))
        self.end = nn.Parameter(torch.zeros(size))
        self.transitions = nn.Parameter(torch.zeros(size, size))
        start, transitions = bio_constraints(tags)
        self.register_buffer("allowed_start", torch.tensor(start))
        self.register_buffer("allowed_edges", torch.tensor(transitions))

    def potentials(self):
        return self.start.masked_fill(~self.allowed_start, -10000), self.transitions.masked_fill(
            ~self.allowed_edges, -10000
        )

    def loss(self, emissions, tags, mask):
        start, edges = self.potentials()
        partition = start + emissions[:, 0]
        gold = start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        last = tags[:, 0]
        for position in range(1, emissions.shape[1]):
            current = tags[:, position]
            local = edges[last, current] + emissions[:, position].gather(1, current[:, None]).squeeze(1)
            gold = gold + torch.where(mask[:, position], local, 0)
            last = torch.where(mask[:, position], current, last)
            candidates = partition[:, :, None] + edges + emissions[:, position, None, :]
            partition = torch.where(mask[:, position, None], candidates.logsumexp(dim=1), partition)
        return ((partition + self.end).logsumexp(dim=1) - gold - self.end[last]).mean()

    def decode(self, emissions, mask):
        start, edges = self.potentials()
        best = start + emissions[:, 0]
        backtrace = []
        for position in range(1, emissions.shape[1]):
            value, previous = (best[:, :, None] + edges).max(dim=1)
            best = torch.where(mask[:, position, None], value + emissions[:, position], best)
            backtrace.append(previous.tolist())
        return backtrack(best + self.end, backtrace, mask)


def backtrack(scores, backtrace, mask):
    final_tags = scores.argmax(dim=1).tolist()
    output = []
    for index, (length, final) in enumerate(zip(mask.sum(dim=1).tolist(), final_tags)):
        sequence = [final]
        for previous in reversed(backtrace[:length - 1]):
            sequence.append(previous[index][sequence[-1]])
        output.append(list(reversed(sequence)))
    return output


class MaximumEntropyMarkovModel(nn.Module):
    def __init__(self, tags):
        super().__init__()
        size = len(tags)
        self.start = nn.Parameter(torch.zeros(size))
        self.transitions = nn.Parameter(torch.zeros(size, size))
        start, transitions = bio_constraints(tags)
        self.register_buffer("allowed_start", torch.tensor(start))
        self.register_buffer("allowed_edges", torch.tensor(transitions))

    def loss(self, emissions, tags, mask):
        initial = (self.start + emissions[:, :1]).masked_fill(~self.allowed_start, -10000)
        previous = tags[:, :-1]
        transitions = self.transitions[previous].masked_fill(~self.allowed_edges[previous], -10000)
        logits = torch.cat((initial, emissions[:, 1:] + transitions), dim=1)
        return F.cross_entropy(logits[mask], tags[mask])

    def decode(self, emissions, mask):
        best = (self.start + emissions[:, 0]).masked_fill(~self.allowed_start, -10000).log_softmax(dim=1)
        edges = self.transitions.masked_fill(~self.allowed_edges, -10000)
        trace = []
        for position in range(1, emissions.shape[1]):
            local = (edges + emissions[:, position, None]).log_softmax(dim=2)
            scores, previous = (best[:, :, None] + local).max(dim=1)
            best = torch.where(mask[:, position, None], scores, best)
            trace.append(previous.tolist())
        return backtrack(best, trace, mask)


class GlobalPointer(nn.Module):
    def __init__(self, width, heads, head_size):
        super().__init__()
        self.heads, self.head_size = heads, head_size
        self.project = nn.Linear(width, heads * head_size * 2)

    def rotate(self, vectors):
        length = vectors.shape[1]
        inv_freq = 10000 ** (-torch.arange(0, self.head_size, 2, device=vectors.device) / self.head_size)
        angles = torch.arange(length, device=vectors.device)[:, None] * inv_freq
        a, b = vectors[..., 0::2], vectors[..., 1::2]
        cos, sin = angles.cos()[None, :, None, :], angles.sin()[None, :, None, :]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)

    def forward(self, hidden):
        batch, length, _ = hidden.shape
        values = self.project(hidden).reshape(batch, length, self.heads, 2, self.head_size)
        query, key = values.unbind(dim=3)
        return torch.einsum("bmhd,bnhd->bhmn", self.rotate(query), self.rotate(key)) / self.head_size**0.5


class BiaffineSpanHead(nn.Module):
    def __init__(self, width, heads, projection):
        super().__init__()
        self.start = nn.Linear(width, projection)
        self.end = nn.Linear(width, projection)
        self.weights = nn.Parameter(torch.empty(heads, projection + 1, projection + 1))
        nn.init.xavier_uniform_(self.weights)

    def forward(self, hidden):
        start = F.pad(self.start(hidden).relu(), (0, 1), value=1)
        end = F.pad(self.end(hidden).relu(), (0, 1), value=1)
        return torch.einsum("bmi,hij,bnj->bhmn", start, self.weights, end)


def pointer_mask(mask):
    return mask[:, None, :, None] & mask[:, None, None, :] & torch.ones(
        mask.shape[1], mask.shape[1], device=mask.device, dtype=torch.bool
    ).triu()


def pointer_loss(logits, labels, mask):
    valid = pointer_mask(mask)
    zeros = torch.zeros_like(logits[:, :, 0, :1])
    negative = logits.masked_fill(~valid | labels, float("-inf")).flatten(2)
    positive = (-logits).masked_fill(~valid | ~labels, float("-inf")).flatten(2)
    return (torch.cat((negative, zeros), dim=-1).logsumexp(-1)
            + torch.cat((positive, zeros), dim=-1).logsumexp(-1)).mean()


def encoder_metadata(metadata, model_config, training, lexicon):
    name = metadata["model"]
    if name == "lattice_lstm_crf":
        lexicon = [word for word in lexicon if len(word) > 1]
    metadata["lexicon"] = sorted(set(lexicon))
    metadata["lexicon_dimension"] = integer(model_config, "lexicon_dim", 32)
    metadata["dropout"] = number(model_config, "dropout", 0.1, minimum=0, maximum=0.999)
    if name in FEATURE_MODELS:
        metadata["features"] = sorted({
            feature
            for row in training
            for index in range(len(row["text"]))
            for feature in character_features(row["text"], index)
        })
        return None
    if name in RECURRENT_MODELS:
        metadata["vocab"] = vocab(training, integer(model_config, "min_char_count", 1))
        metadata["embedding_dimension"] = integer(model_config, "embedding_dim", 64)
        metadata["hidden_dimension"] = integer(model_config, "hidden_dim", 64)
        return None

    from transformers import BertConfig, BertModel, BertTokenizerFast

    pretrained = model_config.get("bert_pretrained")
    if pretrained:
        tokenizer = BertTokenizerFast.from_pretrained(model_config.get("bert_tokenizer", pretrained))
        encoder = BertModel.from_pretrained(pretrained, add_pooling_layer=False)
        metadata["bert_tokenizer"] = tokenizer.backend_tokenizer.to_str()
        metadata["bert_unknown"] = tokenizer.unk_token_id
        metadata["bert_pad"] = tokenizer.pad_token_id
        metadata["bert_cls"] = tokenizer.cls_token_id
        metadata["bert_sep"] = tokenizer.sep_token_id
        metadata["bert_config"] = encoder.config.to_dict()
        if any(metadata[key] is None for key in ("bert_unknown", "bert_pad", "bert_cls", "bert_sep")):
            raise ValueError("BERT tokenizer requires unk, pad, cls and sep token IDs")
        if max(tokenizer.get_vocab().values()) >= encoder.config.vocab_size:
            raise ValueError("BERT tokenizer IDs exceed the model vocabulary")
    else:
        metadata["bert_vocab"] = {char: index for index, char in enumerate(vocab(training)[2:], 4)}
        metadata.update(bert_pad=0, bert_unknown=1, bert_cls=2, bert_sep=3, bert_lower_case=False)
        width = integer(model_config, "bert_hidden_size", 64)
        heads = integer(model_config, "bert_attention_heads", 4)
        if width % heads:
            raise ValueError("bert_hidden_size must be divisible by bert_attention_heads")
        metadata["bert_config"] = BertConfig(
            vocab_size=len(metadata["bert_vocab"]) + 4,
            hidden_size=width,
            num_hidden_layers=integer(model_config, "bert_layers", 2),
            num_attention_heads=heads,
            intermediate_size=width * 4,
            max_position_embeddings=integer(model_config, "max_length", 256) + 2,
            pad_token_id=0,
            hidden_dropout_prob=metadata["dropout"],
            attention_probs_dropout_prob=metadata["dropout"],
        ).to_dict()
        encoder = None
    max_positions = metadata["bert_config"]["max_position_embeddings"] - 2
    metadata["max_length"] = integer(model_config, "max_length", max_positions)
    if metadata["max_length"] > max_positions:
        raise ValueError(f"max_length exceeds the BERT encoder limit of {max_positions} characters")
    if name in SPAN_MODELS:
        metadata["threshold"] = number(model_config, "threshold", 0.0)
        if name == "global_pointer":
            metadata["pointer_head_size"] = integer(model_config, "pointer_head_size", 32)
            if metadata["pointer_head_size"] % 2:
                raise ValueError("pointer_head_size must be even")
        else:
            metadata["span_projection_size"] = integer(model_config, "span_projection_size", 32)
    return encoder


class TaggingModel(nn.Module):
    def __init__(self, metadata, encoder=None):
        super().__init__()
        self.name = metadata["model"]
        self.dropout = nn.Dropout(metadata["dropout"])
        self.lexicon = None
        self.position_in_token = None
        if self.name in FEATURE_MODELS:
            width = len(metadata["tags"])
            self.feature_weights = nn.Embedding(len(metadata["features"]) + 1, width, padding_idx=0)
            nn.init.zeros_(self.feature_weights.weight)
        elif self.name in RECURRENT_MODELS:
            width = metadata["hidden_dimension"] * 2
            self.characters = nn.Embedding(
                len(metadata["vocab"]), metadata["embedding_dimension"], padding_idx=0
            )
            if self.name == "lattice_lstm_crf":
                self.recurrent = LatticeBiLSTM(
                    metadata["embedding_dimension"], metadata["lexicon_dimension"], metadata["hidden_dimension"]
                )
            else:
                self.recurrent = nn.LSTM(metadata["embedding_dimension"], metadata["hidden_dimension"],
                                         batch_first=True, bidirectional=True)
        else:
            from transformers import BertConfig, BertModel

            self.bert = encoder if encoder is not None else BertModel(
                BertConfig.from_dict(metadata["bert_config"]), add_pooling_layer=False
            )
            width = self.bert.config.hidden_size
            if "bert_tokenizer" in metadata:
                self.position_in_token = nn.Embedding(metadata["max_length"] + 1, width, padding_idx=0)
        if metadata["lexicon"] or self.name == "lattice_lstm_crf":
            lex_width = metadata["lexicon_dimension"]
            self.lexicon = nn.Embedding(len(metadata["lexicon"]) + 1, lex_width, padding_idx=0)
            if self.name != "lattice_lstm_crf":
                width += lex_width
        if self.name == "global_pointer":
            self.head = GlobalPointer(width, len(metadata["types"]), metadata["pointer_head_size"])
        elif self.name == "biaffine":
            self.head = BiaffineSpanHead(width, len(metadata["types"]), metadata["span_projection_size"])
        elif self.name not in FEATURE_MODELS or self.lexicon is not None:
            self.head = nn.Linear(width, len(metadata["tags"]))
        else:
            self.head = nn.Identity()
        self.decoder = None
        if self.name.endswith("crf"):
            self.decoder = LinearChainCRF(metadata["tags"])
        elif self.name == "memm":
            self.decoder = MaximumEntropyMarkovModel(metadata["tags"])

    def forward(self, inputs, mask, lexical):
        if self.name in FEATURE_MODELS:
            hidden = self.feature_weights(inputs).sum(dim=2)
        elif self.name == "bilstm_crf":
            embedded = self.dropout(self.characters(inputs))
            packed = pack_padded_sequence(embedded, mask.sum(dim=1).cpu(), batch_first=True,
                                          enforce_sorted=False)
            hidden, _ = pad_packed_sequence(self.recurrent(packed)[0], batch_first=True)
        elif self.name == "lattice_lstm_crf":
            embedded = self.dropout(self.characters(inputs))
            hidden = self.recurrent(embedded, self.lexicon.weight, lexical)
        elif self.position_in_token is not None:
            tokens = self.bert(input_ids=inputs.ids, attention_mask=inputs.attention).last_hidden_state
            aligned = tokens.gather(1, inputs.alignment[:, :, None].expand(-1, -1, tokens.shape[2]))
            hidden = aligned + self.position_in_token(inputs.positions)
        else:
            attention = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < (
                mask.sum(dim=1, keepdim=True) + 2
            )
            hidden = self.bert(input_ids=inputs, attention_mask=attention).last_hidden_state[:, 1:-1]
        if self.lexicon is not None and self.name != "lattice_lstm_crf":
            vectors = self.lexicon(lexical).sum(dim=2)
            sizes = lexical.ne(0).sum(dim=2, keepdim=True).clamp(min=1)
            hidden = torch.cat((hidden, vectors / sizes), dim=-1)
        if self.name not in FEATURE_MODELS:
            hidden = self.dropout(hidden)
        return self.head(hidden)


def integer(config, key, default):
    value = config.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def number(config, key, default, *, minimum=float("-inf"), maximum=float("inf")):
    value = config.get(key, default)
    if type(value) not in (int, float) or not isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be a number between {minimum} and {maximum}")
    return value


class WordPieceInputs(NamedTuple):
    ids: torch.Tensor
    attention: torch.Tensor
    alignment: torch.Tensor
    positions: torch.Tensor

    def to(self, device):
        return WordPieceInputs(*(value.to(device) for value in self))


def character_alignment(length, offsets):
    """Assign each codepoint a token index and its position inside that token."""
    aligned = [-1] * length
    within_token = [0] * length
    for index, (start, end) in enumerate(offsets):
        for position in range(start, min(end, length)):
            if aligned[position] == -1:
                aligned[position] = index
                within_token[position] = position - start + 1
    following = [length] * length
    next_position = length
    for position in range(length - 1, -1, -1):
        following[position] = next_position
        if aligned[position] != -1:
            next_position = position
    previous = -length
    for position in range(length):
        if within_token[position]:
            previous = position
            continue
        after = following[position]
        if previous >= 0 and (after == length or position - previous <= after - position):
            aligned[position] = aligned[previous]
        elif after < length:
            aligned[position] = aligned[after]
        else:
            aligned[position] = 0
    return torch.tensor(aligned), torch.tensor(within_token)


class Batcher:
    def __init__(self, metadata, device):
        self.metadata, self.device = metadata, device
        self.name = metadata["model"]
        self.features = {feature: index for index, feature in enumerate(metadata.get("features", ()), 1)}
        self.vocab = {char: index for index, char in enumerate(metadata.get("vocab", ()))}
        self.lexicon = Trie((word, index) for index, word in enumerate(metadata["lexicon"], 1))
        self.tags = {tag: index for index, tag in enumerate(metadata["tags"])}
        self.types = {label: index for index, label in enumerate(metadata["types"])}
        self.tokenizer = None
        if "bert_tokenizer" in metadata:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_str(metadata["bert_tokenizer"])
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()

    def wordpiece_inputs(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        limit = self.metadata["bert_config"]["max_position_embeddings"]
        if any(len(encoding.ids) > limit for encoding in encodings):
            raise ValueError(f"tokenized text exceeds the BERT limit of {limit} WordPiece tokens")
        alignment, positions = zip(*(character_alignment(len(text), encoding.offsets)
                                     for text, encoding in zip(texts, encodings)))
        return WordPieceInputs(
            pad_sequence([torch.tensor(encoding.ids) for encoding in encodings], batch_first=True,
                         padding_value=self.metadata["bert_pad"]),
            pad_sequence([torch.tensor(encoding.attention_mask) for encoding in encodings], batch_first=True),
            pad_sequence(alignment, batch_first=True),
            pad_sequence(positions, batch_first=True),
        )

    def inputs(self, texts):
        if self.name in FEATURE_MODELS:
            feature_rows = [
                torch.tensor([self.features.get(feature, 0) for feature in character_features(text, index)])
                for text in texts for index in range(len(text))
            ]
            padded = pad_sequence(feature_rows, batch_first=True)
            return pad_sequence(padded.split([len(text) for text in texts]), batch_first=True)
        if self.name in RECURRENT_MODELS:
            return pad_sequence([torch.tensor([self.vocab.get(char, 1) for char in text])
                                 for text in texts], batch_first=True)
        if self.tokenizer is not None:
            return self.wordpiece_inputs(texts)
        metadata = self.metadata
        vocabulary = metadata["bert_vocab"]
        sequences = []
        for text in texts:
            unknown = metadata["bert_unknown"]
            char_ids = [vocabulary.get(char.lower() if metadata["bert_lower_case"] else char, unknown)
                        for char in text]
            sequences.append(torch.tensor([metadata["bert_cls"], *char_ids, metadata["bert_sep"]]))
        return pad_sequence(sequences, batch_first=True, padding_value=metadata["bert_pad"])

    def lexical(self, texts):
        if self.name == "lattice_lstm_crf":
            return [(len(text), list(self.lexicon.matches(text))) for text in texts]
        if not self.metadata["lexicon"]:
            return None
        tokens = []
        for text in texts:
            sets = [set() for _ in text]
            for start, end, index in self.lexicon.matches(text):
                for position in range(start, end):
                    sets[position].add(index)
            tokens.extend(torch.tensor(sorted(items) or [0]) for items in sets)
        padded = pad_sequence(tokens, batch_first=True)
        return pad_sequence(padded.split([len(text) for text in texts]), batch_first=True)

    def __call__(self, rows, *, labeled):
        texts = [row["text"] for row in rows]
        length = max(map(len, texts))
        limit = self.metadata.get("max_length")
        if limit is not None and length > limit:
            raise ValueError(f"record text has {length} characters, exceeding max_length={limit}")
        mask = torch.arange(length)[None, :] < torch.tensor([len(text) for text in texts])[:, None]
        labels = None
        if labeled and self.name in SPAN_MODELS:
            labels = torch.zeros((len(rows), len(self.types), length, length), dtype=torch.bool)
            for index, row in enumerate(rows):
                for entity in row["entities"]:
                    labels[index, self.types[entity["type"]], entity["start"], entity["end"] - 1] = True
        elif labeled:
            labels = pad_sequence([torch.tensor([self.tags[tag] for tag in spans_to_bio(row)])
                                   for row in rows], batch_first=True)
        parts = self.inputs(texts), mask, self.lexical(texts), labels
        return tuple(value.to(self.device) if isinstance(value, (torch.Tensor, WordPieceInputs)) else value
                     for value in parts)


def init_embedding(embedding, tokens, path, *, offset=0):
    if path is None:
        return
    lookup = {word: index + offset for index, word in enumerate(tokens)}
    width = embedding.embedding_dim
    with Path(path).open(encoding="utf-8-sig") as stream, torch.no_grad():
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            if number == 1 and len(fields) == 2 and all(field.isdecimal() for field in fields):
                if int(fields[1]) != width:
                    raise ValueError(f"{path} declares embedding dimension {fields[1]}, expected {width}")
                continue
            word, *values = fields
            if word not in lookup:
                continue
            if len(values) != width:
                raise ValueError(f"{path}:{number} expected a {width}-dimensional vector")
            vector = torch.tensor([float(value) for value in values])
            if not vector.isfinite().all():
                raise ValueError(f"{path}:{number} contains a non-finite embedding")
            embedding.weight[lookup[word]].copy_(vector)


def device_for(config):
    return torch.device(config.get("device", "cpu"))


def train(metadata, config, rows, valid, lexicon):
    seed = config.get("seed", 13)
    randomizer = random.Random(seed)
    torch.manual_seed(seed)
    if "num_threads" in config:
        torch.set_num_threads(integer(config, "num_threads", 1))
    device = device_for(config)
    encoder = encoder_metadata(metadata, config, rows, lexicon)
    model = TaggingModel(metadata, encoder).to(device)
    embedding_path = config.get("word2vec_path", config.get("embedding_path"))
    if embedding_path and metadata["model"] not in RECURRENT_MODELS:
        raise ValueError("word2vec_path requires bilstm_crf or lattice_lstm_crf")
    if embedding_path:
        init_embedding(model.characters, metadata["vocab"][2:], embedding_path, offset=2)
    lexicon_path = config.get("lexicon_word2vec_path")
    if lexicon_path and not metadata["lexicon"]:
        raise ValueError("lexicon_word2vec_path requires a lexicon")
    if lexicon_path:
        init_embedding(model.lexicon, metadata["lexicon"], lexicon_path, offset=1)
    epochs = integer(config, "epochs", 10)
    batch_size = integer(config, "batch_size", 16)
    bert_pretrained = config.get("bert_pretrained") and metadata["model"] in BERT_MODELS
    lr = number(config, "learning_rate", 2e-5 if bert_pretrained else 0.01, minimum=1e-12)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    batcher = Batcher(metadata, device)
    rows = [row for row in rows if row["text"]]
    best_score = -1.0
    metrics = None
    for _ in range(epochs):
        model.train()
        randomizer.shuffle(rows)
        for start in range(0, len(rows), batch_size):
            inputs, mask, lexical, labels = batcher(rows[start:start + batch_size], labeled=True)
            values = model(inputs, mask, lexical)
            if metadata["model"] in SPAN_MODELS:
                loss = pointer_loss(values, labels, mask)
            elif model.decoder is not None:
                loss = model.decoder.loss(values, labels, mask)
            else:
                loss = F.cross_entropy(values[mask], labels[mask])
            step(loss, optimizer, max_grad_norm=5)
        if valid is not None:
            current = score(valid, predictions(valid, predict(model, metadata, valid, device, batch_size)))
            if current["f1"] >= best_score:
                best_score = current["f1"]
                metrics = current
                checkpoint = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if valid is None:
        checkpoint = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    return checkpoint, metrics


@torch.inference_mode()
def predict(model, metadata, rows, device, batch_size):
    model.eval()
    batcher = Batcher(metadata, device)
    estimates = {}
    nonempty = [row for row in rows if row["text"]]
    for start in range(0, len(nonempty), batch_size):
        batch = nonempty[start:start + batch_size]
        inputs, mask, lexical, _ = batcher(batch, labeled=False)
        values = model(inputs, mask, lexical)
        if metadata["model"] in SPAN_MODELS:
            selected = (values > metadata["threshold"]) & pointer_mask(mask)
            confidence = values[selected].tolist()
            groups = [[] for _ in batch]
            for (index, label, begin, end), strength in zip(selected.nonzero().tolist(), confidence):
                groups[index].append((strength, (begin, end + 1, metadata["types"][label])))
            if metadata["mode"] == "flat":
                groups = [nonoverlapping(span for _, span in sorted(group, key=lambda item: (-item[0], item[1])))
                          for group in groups]
            else:
                groups = [[span for _, span in group] for group in groups]
        else:
            if model.decoder is not None:
                paths = model.decoder.decode(values, mask)
            else:
                paths = [sequence[:length] for sequence, length in
                         zip(values.argmax(dim=2).tolist(), mask.sum(1).tolist())]
            groups = [bio_to_spans([metadata["tags"][index] for index in sequence]) for sequence in paths]
        estimates.update((row["id"], spans) for row, spans in zip(batch, groups))
    return [estimates.get(row["id"], []) for row in rows]
