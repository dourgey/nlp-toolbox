"""Training objectives for continuous bag-of-words, skip-gram and GloVe."""
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nlp_toolbox.training import step


def positive_int(cfg, key, default):
    value = cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def window_examples(sentences, window, model):
    for sentence in sentences:
        for pos, target in enumerate(sentence):
            context = sentence[max(0, pos - window):pos] + sentence[pos + 1:pos + window + 1]
            if model == "cbow" and context:
                yield context, target
            elif model == "skipgram":
                for other in context:
                    yield [target], other


def cooccurrences(sentences, window):
    counts = Counter()
    for sentence in sentences:
        for i, left in enumerate(sentence):
            for distance, right in enumerate(sentence[i + 1:i + window + 1], 1):
                counts[left, right] += 1 / distance
                counts[right, left] += 1 / distance
    return [(a, b, weight) for (a, b), weight in counts.items()]


def negative_ids(targets, noise, count):
    # Sample exactly from the noise distribution conditioned on excluding the target.
    cumulative = noise.cumsum(0)
    left = cumulative[targets] - noise[targets]
    draws = torch.rand(len(targets), count, device=targets.device) * (1 - noise[targets, None])
    draws = torch.where(draws >= left[:, None], draws + noise[targets, None], draws)
    return torch.searchsorted(cumulative, draws).clamp_max(len(noise) - 1)


def fit_vectors(sentences, counts, cfg):
    model = cfg["model"]
    window = positive_int(cfg, "window", 3)
    dimension = positive_int(cfg, "dimension", 48)
    epochs = positive_int(cfg, "epochs", 10)
    batch_size = positive_int(cfg, "batch_size", 128)
    negatives = positive_int(cfg, "negative_samples", 5)
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(cfg.get("device", "cpu"))
    source = nn.Embedding(len(counts), dimension, device=device)
    target = nn.Embedding(len(counts), dimension, device=device)
    nn.init.uniform_(source.weight, -0.5 / dimension, 0.5 / dimension)
    nn.init.zeros_(target.weight)
    params = list(source.parameters()) + list(target.parameters())
    if model == "glove":
        left_bias = nn.Embedding(len(counts), 1, device=device)
        right_bias = nn.Embedding(len(counts), 1, device=device)
        nn.init.zeros_(left_bias.weight)
        nn.init.zeros_(right_bias.weight)
        params.extend([left_bias.weight, right_bias.weight])
        examples = cooccurrences(sentences, window)
    else:
        examples = list(window_examples(sentences, window, model))
    if not examples:
        raise ValueError("need a sentence containing two in-vocabulary tokens")
    noise = torch.as_tensor(counts, dtype=torch.float64, device=device).pow(0.75)
    noise /= noise.sum()
    optimizer = torch.optim.Adam(params, lr=float(cfg.get("lr", 0.025)))
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(examples))
        total = 0.
        for start in range(0, len(order), batch_size):
            batch = [examples[i] for i in order[start:start + batch_size]]
            if model == "glove":
                a, b, x = zip(*batch)
                a = torch.tensor(a, device=device)
                b = torch.tensor(b, device=device)
                x = torch.tensor(x, dtype=torch.float32, device=device)
                score = (source(a) * target(b)).sum(1) + left_bias(a)[:, 0] + right_bias(b)[:, 0]
                loss = ((x / 100).clamp(max=1).pow(0.75) * (score - x.log()).square()).mean()
            else:
                contexts, labels = zip(*batch)
                flat = torch.tensor([i for c in contexts for i in c], device=device)
                offsets = torch.tensor(np.cumsum([0] + [len(c) for c in contexts[:-1]]), device=device)
                hidden = F.embedding_bag(flat, source.weight, offsets, mode="mean")
                labels = torch.tensor(labels, device=device)
                positive = (hidden * target(labels)).sum(1)
                negative = (hidden[:, None] * target(negative_ids(labels, noise, negatives))).sum(2)
                loss = -(F.logsigmoid(positive) + F.logsigmoid(-negative).sum(1)).mean()
            step(loss, optimizer)
            total += loss.item() * len(batch)
        losses.append(total / len(examples))
    embedding = source.weight + target.weight if model == "glove" else source.weight
    return embedding.detach().cpu().numpy(), losses
