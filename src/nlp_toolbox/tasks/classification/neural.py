"""Training loop shared by the PyTorch baselines and BERT fine-tuning."""

from pathlib import Path
import random

import torch
from torch.nn import functional as F

from nlp_toolbox.training import step

from .networks import TextClassifier
from .tokens import TokenEncoder, initialize_word2vec


def _device(options):
    device = options["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("params.device requests CUDA, but CUDA is unavailable")
    if device == "cpu":
        torch.set_num_threads(options["num_threads"])
    return torch.device(device)


class BertEncoder:
    def __init__(self, tokenizer, max_tokens):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, texts):
        return self.tokenizer(texts, truncation=True, padding=True, max_length=self.max_tokens, return_tensors="pt")


class NeuralPipeline:
    def __init__(self, classifier, encode, labels, options, device):
        self.classifier = classifier.to(device)
        self.encode = encode
        self.labels = labels
        self.label_indices = {label: index for index, label in enumerate(labels)}
        self.batch_size = options["batch_size"]
        self.device = device

    def _logits(self, texts):
        inputs = {name: tensor.to(self.device) for name, tensor in self.encode(texts).items()}
        output = self.classifier(**inputs)
        return output if isinstance(output, torch.Tensor) else output.logits

    def _batches(self, texts, labels=None, indices=None):
        if indices is None:
            indices = range(len(texts))
        for start in range(0, len(indices), self.batch_size):
            selected = indices[start:start + self.batch_size]
            batch_texts = [texts[index] for index in selected]
            targets = None
            if labels is not None:
                targets = torch.tensor([self.label_indices[labels[index]] for index in selected], device=self.device)
            yield batch_texts, targets

    @torch.inference_mode()
    def predict(self, texts):
        self.classifier.eval()
        predictions = []
        for batch_texts, _ in self._batches(texts):
            predictions.extend(self.labels[index] for index in self._logits(batch_texts).argmax(dim=1).tolist())
        return predictions

    @torch.inference_mode()
    def validation_loss(self, texts, labels):
        self.classifier.eval()
        total = sum(
            F.cross_entropy(self._logits(batch), targets, reduction="sum").item()
            for batch, targets in self._batches(texts, labels)
        )
        return total / len(texts)


def _bert(checkpoint, labels, max_tokens, *, local=False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=local)
    if local:
        classifier = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    else:
        classifier = AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: index for index, label in enumerate(labels)},
            ignore_mismatched_sizes=True,
        )
    position_limit = getattr(classifier.config, "max_position_embeddings", max_tokens)
    return classifier, BertEncoder(tokenizer, min(max_tokens, position_limit))


def train(model, texts, targets, labels, validation, options, seed):
    device = _device(options)
    torch.manual_seed(seed)
    order = list(range(len(texts)))
    rng = random.Random(seed)
    matched = None
    if model == "bert":
        classifier, encode = _bert(options["checkpoint"], labels, options["max_tokens"])
    else:
        encode = TokenEncoder(model, options).fit(texts)
        classifier = TextClassifier(model, len(encode.vocabulary), len(labels), options)
        if options["word2vec"]:
            matched = initialize_word2vec(classifier.embedding, encode.vocabulary, options["word2vec"])
        classifier.embedding.weight.requires_grad_(not options["freeze_embeddings"])
    pipeline = NeuralPipeline(classifier, encode, labels, options, device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=options["learning_rate"])
    history = []
    best_loss = float("inf")
    best_weights = None
    best_epoch = options["epochs"]
    for epoch in range(1, options["epochs"] + 1):
        rng.shuffle(order)
        classifier.train()
        loss_sum = 0.0
        for batch_texts, batch_targets in pipeline._batches(texts, targets, order):
            loss = F.cross_entropy(pipeline._logits(batch_texts), batch_targets)
            step(loss, optimizer)
            loss_sum += loss.item() * len(batch_texts)
        entry = {"epoch": epoch, "train_loss": loss_sum / len(texts)}
        if validation is not None:
            validation_loss = pipeline.validation_loss(*validation)
            entry["valid_loss"] = validation_loss
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                best_weights = {name: value.detach().to("cpu", copy=True) for name, value in classifier.state_dict().items()}
        history.append(entry)
    if best_weights is not None:
        classifier.load_state_dict(best_weights)
    details = {"history": history, "best_epoch": best_epoch}
    if matched is not None:
        details["word2vec_matches"] = matched
    return pipeline, details


def save(pipeline, model, path):
    if model == "bert":
        pipeline.classifier.save_pretrained(path)
        pipeline.encode.tokenizer.save_pretrained(path)
    else:
        torch.save({"weights": pipeline.classifier.state_dict(), "vocabulary": pipeline.encode.vocabulary}, path)


def load(model, path: Path, labels, options):
    device = _device(options)
    if model == "bert":
        classifier, encode = _bert(path, labels, options["max_tokens"], local=True)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        vocabulary = checkpoint["vocabulary"]
        encode = TokenEncoder(model, options, vocabulary)
        classifier = TextClassifier(model, len(vocabulary), len(labels), options)
        classifier.load_state_dict(checkpoint["weights"])
    return NeuralPipeline(classifier, encode, labels, options, device)
