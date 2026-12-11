from __future__ import annotations

import hashlib
import json
import random
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from nlp_toolbox.core import write_json
from nlp_toolbox.training import step

from .data import RetrievalData
from .settings import DenseSettings, TrainingSettings


def checkpoint_source(settings: DenseSettings, output_dir: Path, *, train: bool) -> tuple[str, str | None]:
    if settings.checkpoint is not None:
        if not settings.checkpoint.is_dir():
            raise ValueError(f"checkpoint directory is missing at {settings.checkpoint}")
        return str(settings.checkpoint), None
    pointer = output_dir / "checkpoint.json"
    if train or not pointer.exists():
        return settings.pretrained, settings.revision
    try:
        saved = json.loads(pointer.read_text(encoding="utf-8"))
        if (saved["pretrained"], saved["revision"]) != (settings.pretrained, settings.revision):
            raise ValueError(f"checkpoint in {output_dir} uses a different pretrained source; set model_params.checkpoint or choose another output_dir")
        checkpoint = output_dir / "checkpoints" / uuid.UUID(saved["generation"]).hex
        if not checkpoint.is_dir():
            raise ValueError(f"checkpoint directory is missing at {checkpoint}")
    except (KeyError, TypeError, AttributeError, OSError) as exc:
        raise ValueError(f"invalid checkpoint pointer at {pointer}") from exc
    return str(checkpoint), None


class DenseEncoder:
    def __init__(self, settings: DenseSettings, source: str, revision: str | None):
        device = settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use model_params.device: cpu or auto")
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("dual_encoder requires a pretrained fast tokenizer")
        if settings.max_length > self.tokenizer.model_max_length:
            raise ValueError(f"model_params.max_length exceeds the tokenizer limit of {self.tokenizer.model_max_length}")
        model, loading = AutoModel.from_pretrained(source, revision=revision, output_loading_info=True)
        self.model = model.to(self.device)
        prefix = self.model.base_model_prefix
        missing_backbone = [key for key in loading["missing_keys"] if not key.removeprefix(prefix + ".").startswith("pooler.")]
        if missing_backbone:
            raise ValueError(f"pretrained encoder is missing parameters: {', '.join(missing_backbone)}")

    @property
    def dimensions(self) -> int:
        return self.model.config.hidden_size

    def fingerprint(self) -> str:
        config = self.model.config.to_dict()
        for key in ("_name_or_path", "transformers_version", "torch_dtype"):
            config.pop(key, None)
        behavior = {
            "model_config": config,
            "tokenizer": json.loads(self.tokenizer.backend_tokenizer.to_str()),
            "padding_side": self.tokenizer.padding_side,
            "truncation_side": self.tokenizer.truncation_side,
            "model_input_names": self.tokenizer.model_input_names,
            "max_length": self.settings.max_length,
            "query_prefix": self.settings.query_prefix,
            "passage_prefix": self.settings.passage_prefix,
            "pooling": "attention-masked-mean-l2-v1",
        }
        digest = hashlib.sha256(json.dumps(behavior, sort_keys=True).encode("utf-8"))
        for name, value in sorted(self.model.state_dict().items()):
            if name.removeprefix(self.model.base_model_prefix + ".").startswith("pooler."):
                continue
            digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode("utf-8"))
            raw = value.detach().cpu().reshape(-1).view(torch.uint8).numpy()
            digest.update(raw)
        return digest.hexdigest()

    def forward(self, texts: list[str], *, query: bool) -> torch.Tensor:
        prefix = self.settings.query_prefix if query else self.settings.passage_prefix
        tokens = self.tokenizer(
            [prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=self.settings.max_length,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled.float(), dim=-1)

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        self.model.eval()
        batches = []
        batch_size = self.settings.batch_size
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                embedding = self.forward(texts[start:start + batch_size], query=query)
                batches.append(embedding.cpu().numpy())
        vectors = np.concatenate(batches)
        if not np.isfinite(vectors).all():
            raise ValueError("pretrained encoder produced nonfinite embeddings")
        return vectors

    def save_checkpoint(self, output_dir: Path) -> Path:
        checkpoints = output_dir / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        checkpoint = checkpoints / generation
        with tempfile.TemporaryDirectory(dir=checkpoints) as work:
            self.model.save_pretrained(work)
            self.tokenizer.save_pretrained(work)
            Path(work).rename(checkpoint)
        pointer = {
            "generation": generation,
            "pretrained": self.settings.pretrained,
            "revision": self.settings.revision,
        }
        write_json(output_dir / "checkpoint.json", pointer)
        return checkpoint


def contrastive_loss(
    query_vectors: torch.Tensor,
    doc_vectors: torch.Tensor,
    positives: dict[str, set[str]],
    pairs: list[tuple[str, str]],
    candidates: list[str],
    temperature: float,
) -> torch.Tensor:
    positions = {doc_id: column for column, doc_id in enumerate(candidates)}
    targets = torch.tensor([positions[doc_id] for _, doc_id in pairs], device=query_vectors.device)
    ignored = torch.tensor(
        [[candidate != target and candidate in positives[query] for candidate in candidates] for query, target in pairs],
        device=query_vectors.device,
    )
    scores = query_vectors @ doc_vectors.T / temperature
    return F.cross_entropy(scores.masked_fill(ignored, -torch.inf), targets)


def _sample_negatives(
    randomizer: random.Random,
    corpus_ids: list[str],
    positives: set[str],
    judged_negatives: list[str],
    count: int,
) -> list[str]:
    count = min(count, len(corpus_ids) - len(positives))
    selected = dict.fromkeys(randomizer.sample(judged_negatives, min(count, len(judged_negatives))))
    for _ in range(4 * count):
        if len(selected) == count:
            break
        candidate = randomizer.choice(corpus_ids)
        if candidate not in positives:
            selected[candidate] = None
    if len(selected) < count:
        available = [doc_id for doc_id in corpus_ids if doc_id not in positives and doc_id not in selected]
        selected.update(dict.fromkeys(randomizer.sample(available, count - len(selected))))
    return list(selected)


def train_encoder(
    encoder: DenseEncoder, settings: TrainingSettings, data: RetrievalData, output_dir: Path, seed: int
) -> dict:
    positives = {query: {doc for doc, relevance in judgments.items() if relevance > 0} for query, judgments in data.train_qrels.items()}
    pairs = [(query, doc) for query, docs in sorted(positives.items()) for doc in sorted(docs)]
    if not pairs:
        raise ValueError("training needs at least one positive train_qrels judgment")
    for query, docs in positives.items():
        if len(docs) == len(data.corpus):
            raise ValueError(f"training query {query!r} has no available negative document")
    judged_negatives = {
        query: sorted(doc for doc, relevance in judgments.items() if relevance == 0)
        for query, judgments in data.train_qrels.items()
    }
    randomizer = random.Random(seed)
    corpus_ids = list(data.corpus)
    encoder.model.train()
    optimizer = torch.optim.AdamW(encoder.model.parameters(), lr=settings.learning_rate)
    losses = []
    for _ in range(settings.epochs):
        randomizer.shuffle(pairs)
        epoch_loss = 0.0
        for start in range(0, len(pairs), settings.batch_size):
            batch = pairs[start:start + settings.batch_size]
            candidates = dict.fromkeys(doc for _, doc in batch)
            for query, _ in batch:
                negatives = _sample_negatives(
                    randomizer, corpus_ids, positives[query], judged_negatives[query], settings.negatives_per_query
                )
                candidates.update(dict.fromkeys(negatives))
            candidate_ids = list(candidates)
            queries = encoder.forward([data.train_queries[query] for query, _ in batch], query=True)
            passages = encoder.forward([data.corpus[doc] for doc in candidate_ids], query=False)
            loss = contrastive_loss(queries, passages, positives, batch, candidate_ids, settings.temperature)
            step(loss, optimizer, max_grad_norm=1.0)
            epoch_loss += loss.item() * len(batch)
        losses.append(epoch_loss / len(pairs))
    checkpoint = encoder.save_checkpoint(output_dir)
    return {"checkpoint": str(checkpoint), "epoch_losses": losses, "positive_pairs": len(pairs)}
