"""Fine-tune ClinicalBERT on weakly supervised BIO labels."""

from __future__ import annotations

import argparse
import inspect
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from src.constants import ID2LABEL, LABEL2ID, LABEL_LIST
from src.dataset import ClinicalNERDataset
from src.metrics import compute_token_classification_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def make_split(dataframe: pd.DataFrame, test_size: float, random_seed: int):
    indices = np.arange(len(dataframe))
    stratify = None
    if "medical_specialty" in dataframe.columns:
        candidate = dataframe["medical_specialty"].fillna("unknown").astype(str)
        n_test_examples = int(round(len(dataframe) * test_size))
        if (
            candidate.nunique() > 1
            and candidate.value_counts().min() >= 2
            and n_test_examples >= candidate.nunique()
        ):
            stratify = candidate

    return train_test_split(indices, test_size=test_size, random_state=random_seed, stratify=stratify)


def build_training_arguments(config: dict, output_dir: Path) -> TrainingArguments:
    training_config = config["training"]
    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": training_config["num_train_epochs"],
        "per_device_train_batch_size": training_config["per_device_train_batch_size"],
        "per_device_eval_batch_size": training_config["per_device_eval_batch_size"],
        "learning_rate": training_config["learning_rate"],
        "warmup_steps": training_config["warmup_steps"],
        "weight_decay": training_config["weight_decay"],
        "logging_steps": training_config["logging_steps"],
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",
        "seed": config["random_seed"],
    }
    parameter_names = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameter_names:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/mtsamples_with_bio.pkl"))
    parser.add_argument("--config", type=Path, default=Path("configs/training_config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/clinical_ner_model"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_path.exists():
        raise FileNotFoundError(
            f"Prepared data not found at {args.data_path}. Run `python -m src.data_preparation` first."
        )

    config = load_config(args.config)
    set_seed(config["random_seed"])
    device = select_device()
    print(f"Using device: {device}")

    dataframe = pd.read_pickle(args.data_path)
    if "bio_tokens" not in dataframe.columns:
        raise ValueError("Prepared data must contain a 'bio_tokens' column.")

    train_indices, test_indices = make_split(
        dataframe,
        test_size=config["test_size"],
        random_seed=config["random_seed"],
    )

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        config["model_name"],
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    train_dataset = ClinicalNERDataset(
        dataframe["bio_tokens"].iloc[train_indices].tolist(),
        tokenizer,
        max_length=config["max_length"],
    )
    eval_dataset = ClinicalNERDataset(
        dataframe["bio_tokens"].iloc[test_indices].tolist(),
        tokenizer,
        max_length=config["max_length"],
    )

    trainer = Trainer(
        model=model,
        args=build_training_arguments(config, args.output_dir),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_token_classification_metrics,
    )

    print(f"Training examples: {len(train_dataset):,}")
    print(f"Evaluation examples: {len(eval_dataset):,}")
    trainer.train()

    metrics = trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_metrics("eval", metrics)
    print("Evaluation metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value}")
    print(f"Saved model and metrics to: {args.output_dir}")


if __name__ == "__main__":
    main()
