"""Weak-supervision utilities for creating silver BIO labels."""

from __future__ import annotations

import re
import string
from typing import Iterable, Sequence

Entity = tuple[int, int, str]
BioToken = tuple[str, str]


def keyword_labeler(text: str, keywords_str: object) -> list[Entity]:
    """Locate comma-separated keyword mentions in a clinical note."""
    if not isinstance(keywords_str, str) or not keywords_str.strip():
        return []

    entities: list[Entity] = []
    for keyword in (item.strip() for item in keywords_str.split(",")):
        if not keyword:
            continue
        for match in re.finditer(re.escape(keyword), text, flags=re.IGNORECASE):
            entities.append((match.start(), match.end(), "KEYWORD"))
    return entities


def generate_silver_labels(text: str, keywords_str: object, nlp_model, max_chars: int = 1000) -> list[Entity]:
    """Create weak labels from SciSpaCy disease/chemical entities and supplied keywords."""
    entities: list[Entity] = []
    document = nlp_model(text[:max_chars])

    for entity in document.ents:
        if entity.label_ == "DISEASE":
            entities.append((entity.start_char, entity.end_char, "SYMPTOM"))
        elif entity.label_ == "CHEMICAL":
            entities.append((entity.start_char, entity.end_char, "MEDICATION"))

    entities.extend(keyword_labeler(text, keywords_str))
    return resolve_overlaps(entities)


def resolve_overlaps(entities: Iterable[Entity]) -> list[Entity]:
    """Keep a deterministic, non-overlapping set of spans.

    When spans start at the same character, clinically derived labels take priority
    over generic keyword matches. Later overlapping spans are discarded.
    """
    priority = {"SYMPTOM": 0, "MEDICATION": 1, "PROCEDURE": 2, "KEYWORD": 3}
    ordered = sorted(entities, key=lambda item: (item[0], priority.get(item[2], 99), -(item[1] - item[0])))

    resolved: list[Entity] = []
    last_end = -1
    for start, end, label in ordered:
        if start < 0 or end <= start:
            continue
        if start >= last_end:
            resolved.append((start, end, label))
            last_end = end
    return resolved


def _core_token_span(token: str, start: int) -> tuple[int, int]:
    """Return token offsets after trimming punctuation at its two boundaries."""
    left_trim = len(token) - len(token.lstrip(string.punctuation))
    right_trim = len(token.rstrip(string.punctuation))
    core_start = start + left_trim
    core_end = start + right_trim
    return core_start, core_end


def convert_to_bio(text: str, entities: Sequence[Entity]) -> list[BioToken]:
    """Convert character-level entities to whitespace-token BIO labels.

    The original token surface form is retained, while punctuation is ignored only
    for deciding whether a token belongs to an entity span.
    """
    resolved = resolve_overlaps(entities)
    bio_tokens: list[BioToken] = []
    active_entity: Entity | None = None

    for match in re.finditer(r"\S+", text):
        token = match.group(0)
        core_start, core_end = _core_token_span(token, match.start())
        matched_entity = next(
            (
                entity
                for entity in resolved
                if core_start < core_end and core_start >= entity[0] and core_end <= entity[1]
            ),
            None,
        )

        if matched_entity is None:
            bio_tokens.append((token, "O"))
            active_entity = None
            continue

        prefix = "B" if matched_entity != active_entity else "I"
        bio_tokens.append((token, f"{prefix}-{matched_entity[2]}"))
        active_entity = matched_entity

    return bio_tokens
