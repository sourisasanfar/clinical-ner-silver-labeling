"""Shared label definitions for the clinical NER pipeline."""

LABEL_LIST = [
    "O",
    "B-SYMPTOM",
    "I-SYMPTOM",
    "B-MEDICATION",
    "I-MEDICATION",
    "B-KEYWORD",
    "I-KEYWORD",
]

LABEL2ID = {label: index for index, label in enumerate(LABEL_LIST)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}
