"""Train-only vocabulary, padding, and word2vec initialization."""

from collections import Counter
import math

import torch

from .data import sentences, tokenize


class TokenEncoder:
    def __init__(self, architecture, options, vocabulary=None):
        self.architecture = architecture
        self.options = options
        self.vocabulary = vocabulary

    def _features(self, text):
        if self.architecture == "han":
            return [
                tokens[:self.options["max_words"]]
                for tokens in sentences(text)[:self.options["max_sentences"]]
            ] or [["<unk>"]]
        if self.architecture == "char-cnn":
            tokens = [character for character in text.lower() if not character.isspace()]
        else:
            tokens = tokenize(text)
        tokens = tokens[:self.options["max_tokens"]] or ["<unk>"]
        if self.architecture != "fasttext":
            return [tokens]
        features = [
            " ".join(tokens[start:start + size])
            for size in range(1, min(self.options["word_ngrams"], len(tokens)) + 1)
            for start in range(len(tokens) - size + 1)
        ]
        return [features]

    def fit(self, texts):
        counts = Counter(token for text in texts for segment in self._features(text) for token in segment)
        vocabulary = {"<pad>": 0, "<unk>": 1}
        tokens = sorted(counts, key=lambda token: (-counts[token], token))
        for token in tokens:
            if len(vocabulary) >= self.options["vocab_size"] or counts[token] < self.options["min_count"]:
                break
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
        self.vocabulary = vocabulary
        return self

    def __call__(self, texts):
        documents = [
            [[self.vocabulary.get(token, 1) for token in sentence] for sentence in self._features(text)]
            for text in texts
        ]
        width = max(len(sentence) for document in documents for sentence in document)
        if self.architecture == "han":
            inputs = torch.zeros((len(documents), max(map(len, documents)), width), dtype=torch.long)
            for row, document in enumerate(documents):
                for column, sentence in enumerate(document):
                    inputs[row, column, :len(sentence)] = torch.tensor(sentence)
        else:
            inputs = torch.zeros((len(documents), width), dtype=torch.long)
            for row, (tokens,) in enumerate(documents):
                inputs[row, :len(tokens)] = torch.tensor(tokens)
        return {"token_ids": inputs}


def initialize_word2vec(embedding, vocabulary, path):
    """Stream UTF-8 word2vec text with or without the optional count/dimension header."""
    matched = set()
    with open(path, encoding="utf-8-sig") as source, torch.no_grad():
        for line_number, line in enumerate(source, 1):
            fields = line.split()
            if not fields:
                continue
            if line_number == 1 and len(fields) == 2 and all(field.isdecimal() for field in fields):
                if int(fields[1]) != embedding.embedding_dim:
                    raise ValueError(f"{path}: header dimension must match embedding_dim ({embedding.embedding_dim})")
                continue
            token, *values = fields
            if len(values) != embedding.embedding_dim:
                raise ValueError(f"{path}:{line_number}: expected {embedding.embedding_dim} vector values")
            index = vocabulary.get(token.lower())
            if index is None or index == 0 or index in matched:
                continue
            try:
                vector = [float(value) for value in values]
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid numeric vector") from exc
            if not all(map(math.isfinite, vector)):
                raise ValueError(f"{path}:{line_number}: vector values must be finite")
            embedding.weight[index].copy_(torch.tensor(vector, dtype=embedding.weight.dtype))
            matched.add(index)
    if not matched:
        raise ValueError(f"{path}: no vectors matched the training vocabulary")
    return len(matched)
