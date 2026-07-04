"""Evaluation metrics for BIO token classification."""

from __future__ import annotations

import numpy as np
from seqeval.metrics import f1_score, precision_score, recall_score

from src.constants import ID2LABEL


def compute_token_classification_metrics(eval_predictions) -> dict[str, float]:
    """Compute entity-level precision, recall, and F1 while ignoring masked labels."""
    logits, labels = eval_predictions
    predictions = np.argmax(logits, axis=-1)

    true_labels = []
    true_predictions = []
    for prediction_sequence, label_sequence in zip(predictions, labels):
        example_labels = []
        example_predictions = []
        for prediction, label in zip(prediction_sequence, label_sequence):
            if label == -100:
                continue
            example_labels.append(ID2LABEL[int(label)])
            example_predictions.append(ID2LABEL[int(prediction)])
        true_labels.append(example_labels)
        true_predictions.append(example_predictions)

    return {
        "precision": float(precision_score(true_labels, true_predictions, zero_division=0)),
        "recall": float(recall_score(true_labels, true_predictions, zero_division=0)),
        "f1": float(f1_score(true_labels, true_predictions, zero_division=0)),
    }
