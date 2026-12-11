"""Frozen contextual representations from an installed Transformers encoder."""
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from nlp_toolbox.core import write_json, write_jsonl


def encode(action, config):
    from .text import documents
    from .vectors import positive_int
    output = Path(config["output_dir"])
    data = config["data"]
    if action == "validate":
        if not config.get("checkpoint"):
            raise ValueError("specify a pretrained checkpoint or local model directory")
        return {"documents": len(documents(data["predict"])), "checkpoint": config["checkpoint"]}
    if action != "predict":
        raise ValueError("use predict to extract frozen contextual vectors")
    rows = documents(data["predict"])
    checkpoint = config["checkpoint"]
    pooling = config.get("pooling", "mean")
    if pooling not in {"mean", "cls"}:
        raise ValueError("pooling must be mean or cls")
    device = torch.device(config.get("device", "cpu"))
    batch_size = positive_int(config, "batch_size", 8)
    source = {"revision": config.get("revision")}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **source)
    model = AutoModel.from_pretrained(checkpoint, **source).to(device).eval()
    limit = min(positive_int(config, "max_length", 128), model.config.max_position_embeddings)
    def predictions():
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                inputs = tokenizer([r["text"] for r in batch], padding=True,
                                   truncation=True, max_length=limit, return_tensors="pt").to(device)
                hidden = model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = hidden[:, 0] if pooling == "cls" else (hidden * mask).sum(1) / mask.sum(1)
                for row, vector in zip(batch, pooled.cpu().tolist()):
                    yield {"id": row["id"], "vector": vector}
    write_jsonl(output / "predictions.jsonl", predictions())
    result = {"checkpoint": checkpoint, "revision": model.config._commit_hash,
              "pooling": pooling, "documents": len(rows), "dimension": model.config.hidden_size}
    write_json(output / "representation.json", result)
    return result
