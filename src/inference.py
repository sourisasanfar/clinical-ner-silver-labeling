"""Run ClinicalBERT token classification and medspaCy context post-processing."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.constants import ID2LABEL
from src.context import apply_context


def get_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU in that order."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def decode_bio_predictions(text: str, predictions, offsets, word_ids) -> list[dict]:
    """Decode first-subword BIO predictions into character-aligned entity spans."""
    entities: list[dict] = []
    current: dict | None = None
    seen_word_ids: set[int] = set()

    for prediction, (start, end), word_id in zip(predictions, offsets, word_ids):
        if word_id is None or word_id in seen_word_ids or start == end:
            continue
        seen_word_ids.add(word_id)

        label = ID2LABEL[int(prediction)]
        if label == "O":
            if current is not None:
                current["text"] = text[current["start"] : current["end"]]
                entities.append(current)
                current = None
            continue

        prefix, entity_label = label.split("-", maxsplit=1)
        should_continue = (
            prefix == "I"
            and current is not None
            and current["label"] == entity_label
            and start >= current["end"]
        )

        if should_continue:
            current["end"] = int(end)
            continue

        if current is not None:
            current["text"] = text[current["start"] : current["end"]]
            entities.append(current)
        current = {"label": entity_label, "start": int(start), "end": int(end)}

    if current is not None:
        current["text"] = text[current["start"] : current["end"]]
        entities.append(current)

    return entities


def run_clinical_ner_pipeline(
    text: str,
    model,
    tokenizer,
    device: torch.device | None = None,
    max_length: int = 512,
) -> list[dict]:
    """Extract predicted clinical entities and contextualize them with medspaCy."""
    device = device or get_device()
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    )
    offsets = encoding.pop("offset_mapping")[0].tolist()
    word_ids = encoding.word_ids(batch_index=0)
    inputs = {key: value.to(device) for key, value in encoding.items()}

    model.eval()
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    predictions = torch.argmax(logits, dim=-1).detach().cpu().tolist()

    entities = decode_bio_predictions(text, predictions, offsets, word_ids)
    return apply_context(text, entities)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir).to(device)

    entities = run_clinical_ner_pipeline(
        args.text,
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=args.max_length,
    )
    print(f"Device: {device}")
    for entity in entities:
        print(
            f"[{entity['label']}] {entity['text']!r} | "
            f"negated={entity['negated']} | historical={entity['historical']} | active={entity['active']}"
        )


if __name__ == "__main__":
    main()
