"""Apply medspaCy assertion context to model-predicted entity spans."""

from __future__ import annotations

from collections.abc import Sequence

import medspacy
from medspacy.target_matcher import TargetRule


def _build_context_pipeline(entities: Sequence[dict]):
    """Build a fresh medspaCy pipeline with rules for the model's predicted texts.

    A fresh pipeline avoids retaining target rules across documents. This ensures
    medspaCy receives the predicted phrases as entities before it determines their
    negation and historical context.
    """
    nlp = medspacy.load()
    target_matcher = nlp.get_pipe("medspacy_target_matcher")

    seen_texts: set[tuple[str, str]] = set()
    rules = []
    for entity in entities:
        entity_text = str(entity["text"]).strip()
        label = str(entity["label"])
        key = (entity_text.casefold(), label)
        if entity_text and key not in seen_texts:
            rules.append(TargetRule(entity_text, label))
            seen_texts.add(key)

    if rules:
        target_matcher.add(rules)
    return nlp


def apply_context(text: str, entities: Sequence[dict]) -> list[dict]:
    """Attach negation, historical, and active flags to predicted entities.

    Entity spans are matched by character offsets, not merely phrase text, so a
    repeated phrase in a note receives the assertion status at its own occurrence.
    """
    results = [dict(entity) for entity in entities]
    if not results:
        return results

    nlp = _build_context_pipeline(results)
    document = nlp(text)
    context_by_span = {
        (entity.start_char, entity.end_char): {
            "negated": bool(entity._.is_negated),
            "historical": bool(entity._.is_historical),
        }
        for entity in document.ents
    }

    for entity in results:
        context = context_by_span.get((entity["start"], entity["end"]), {})
        entity["negated"] = context.get("negated", False)
        entity["historical"] = context.get("historical", False)
        entity["active"] = not entity["negated"] and not entity["historical"]

    return results
