"""Small PyTorch implementations of the classification architectures."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_max(values, mask):
    return values.masked_fill(~mask.unsqueeze(-1), torch.finfo(values.dtype).min).amax(dim=1)


def recurrent_output(recurrent, inputs, mask):
    packed = pack_padded_sequence(
        inputs, mask.sum(dim=1).clamp_min(1).cpu(), batch_first=True, enforce_sorted=False,
    )
    packed_outputs, state = recurrent(packed)
    outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=inputs.size(1))
    return outputs, state


class AttentionPool(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(input_size, input_size), nn.Tanh(), nn.Linear(input_size, 1))

    def forward(self, values, mask):
        scores = self.score(values).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=1) * mask
        return (values * weights.unsqueeze(-1)).sum(dim=1)


class FastText(nn.Module):
    def forward(self, embeddings, mask):
        return (embeddings * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)


class TextCNN(nn.Module):
    def __init__(self, embedding_dim, filters, kernels):
        super().__init__()
        self.kernels = kernels
        self.convolutions = nn.ModuleList([nn.Conv1d(embedding_dim, filters, k) for k in kernels])

    def forward(self, embeddings, mask):
        features = embeddings.transpose(1, 2)
        lengths = mask.sum(dim=1)
        pooled = []
        for kernel, convolution in zip(self.kernels, self.convolutions):
            padded = F.pad(features, (0, max(0, kernel - features.size(-1))))
            values = convolution(padded).relu().transpose(1, 2)
            windows = torch.arange(values.size(1), device=values.device)
            valid = windows < (lengths - kernel + 1).clamp_min(1).unsqueeze(1)
            pooled.append(masked_max(values, valid))
        return torch.cat(pooled, dim=1)


class TextRNN(nn.Module):
    def __init__(self, embedding_dim, hidden_size, cell, bidirectional, attention):
        super().__init__()
        cells = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
        self.recurrent = cells[cell](embedding_dim, hidden_size, batch_first=True, bidirectional=bidirectional)
        self.attention = AttentionPool(hidden_size * (2 if bidirectional else 1)) if attention else None

    def forward(self, embeddings, mask):
        outputs, state = recurrent_output(self.recurrent, embeddings, mask)
        if self.attention is not None:
            return self.attention(outputs, mask)
        hidden = state[0] if isinstance(state, tuple) else state
        return hidden.transpose(0, 1).flatten(start_dim=1)


class RCNN(nn.Module):
    def __init__(self, embedding_dim, hidden_size):
        super().__init__()
        self.recurrent = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(embedding_dim + 2 * hidden_size, hidden_size)

    def forward(self, embeddings, mask):
        outputs, _ = recurrent_output(self.recurrent, embeddings, mask)
        left, right = outputs.chunk(2, dim=-1)
        left = F.pad(left[:, :-1], (0, 0, 1, 0))
        right = F.pad(right[:, 1:], (0, 0, 0, 1))
        features = self.projection(torch.cat([left, embeddings, right], dim=-1)).tanh()
        return masked_max(features, mask)


class StructuredAttention(nn.Module):
    def __init__(self, embedding_dim, hidden_size, hops):
        super().__init__()
        self.recurrent = nn.GRU(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.scores = nn.Sequential(nn.Linear(2 * hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hops))

    def forward(self, embeddings, mask):
        outputs, _ = recurrent_output(self.recurrent, embeddings, mask)
        scores = self.scores(outputs).masked_fill(~mask.unsqueeze(-1), -torch.inf)
        return scores.softmax(dim=1).transpose(1, 2).bmm(outputs).flatten(start_dim=1)


class TransformerPool(nn.Module):
    def __init__(self, embedding_dim, options):
        super().__init__()
        self.positions = nn.Embedding(options["max_tokens"], embedding_dim)
        layer = nn.TransformerEncoderLayer(
            embedding_dim, options["heads"], dim_feedforward=4 * embedding_dim,
            dropout=options["dropout"], batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, options["layers"], enable_nested_tensor=False)

    def forward(self, embeddings, mask):
        positions = torch.arange(embeddings.size(1), device=embeddings.device)
        values = self.encoder(embeddings + self.positions(positions), src_key_padding_mask=~mask)
        return (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)


class DPCNN(nn.Module):
    def __init__(self, embedding_dim, filters, blocks):
        super().__init__()
        self.region = nn.Conv1d(embedding_dim, filters, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.ModuleList([nn.Conv1d(filters, filters, 3, padding=1) for _ in range(2)])
            for _ in range(blocks)
        ])

    def forward(self, embeddings, mask):
        values = self.region(embeddings.transpose(1, 2)) * mask.unsqueeze(1)
        for index, (first, second) in enumerate(self.blocks):
            if index:
                values = F.max_pool1d(values.masked_fill(~mask.unsqueeze(1), -torch.inf), 3, stride=2, padding=1)
                mask = mask[:, ::2]
                values = values.masked_fill(~mask.unsqueeze(1), 0.0)
            residual = first(values.relu()) * mask.unsqueeze(1)
            residual = second(residual.relu()) * mask.unsqueeze(1)
            values = values + residual
        return masked_max(values.transpose(1, 2), mask)


class HAN(nn.Module):
    def __init__(self, embedding_dim, hidden_size):
        super().__init__()
        self.word_encoder = nn.GRU(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.word_attention = AttentionPool(2 * hidden_size)
        self.sentence_encoder = nn.GRU(2 * hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.sentence_attention = AttentionPool(2 * hidden_size)

    def forward(self, embeddings, mask):
        batch_size, sentence_count, _, _ = embeddings.shape
        word_mask = mask.flatten(0, 1)
        words, _ = recurrent_output(self.word_encoder, embeddings.flatten(0, 1), word_mask)
        sentences = self.word_attention(words, word_mask).reshape(batch_size, sentence_count, -1)
        sentence_mask = mask.any(dim=2)
        outputs, _ = recurrent_output(self.sentence_encoder, sentences, sentence_mask)
        return self.sentence_attention(outputs, sentence_mask)


class TextClassifier(nn.Module):
    def __init__(self, model, vocabulary_size, label_count, options):
        super().__init__()
        embedding_dim = options["embedding_dim"]
        hidden_size = options["hidden_size"]
        filters = options["filters"]
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        if model == "fasttext":
            self.encoder = FastText()
            feature_count = embedding_dim
        elif model in {"textcnn", "char-cnn"}:
            self.encoder = TextCNN(embedding_dim, filters, options["kernels"])
            feature_count = filters * len(options["kernels"])
        elif model in {"textrnn", "attention"}:
            self.encoder = TextRNN(embedding_dim, hidden_size, options["cell"], options["bidirectional"], model == "attention")
            feature_count = hidden_size * (2 if options["bidirectional"] else 1)
        elif model == "rcnn":
            self.encoder = RCNN(embedding_dim, hidden_size)
            feature_count = hidden_size
        elif model == "dpcnn":
            self.encoder = DPCNN(embedding_dim, filters, options["blocks"])
            feature_count = filters
        elif model == "han":
            self.encoder = HAN(embedding_dim, hidden_size)
            feature_count = 2 * hidden_size
        elif model == "self-attention":
            self.encoder = StructuredAttention(embedding_dim, hidden_size, options["hops"])
            feature_count = 2 * hidden_size * options["hops"]
        elif model == "transformer":
            self.encoder = TransformerPool(embedding_dim, options)
            feature_count = embedding_dim
        else:
            raise ValueError(f"unknown neural architecture: {model}")
        self.dropout = nn.Dropout(options["dropout"])
        self.classifier = nn.Linear(feature_count, label_count)

    def forward(self, token_ids):
        features = self.encoder(self.embedding(token_ids), token_ids.ne(0))
        return self.classifier(self.dropout(features))
