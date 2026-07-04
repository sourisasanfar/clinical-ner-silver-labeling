"""Download MTSamples and create silver BIO labels for model training."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
import spacy
from datasets import load_dataset
from tqdm.auto import tqdm

from src.silver_labeling import convert_to_bio, generate_silver_labels


def load_and_clean_mtsamples(dataset_name: str = "harishnair04/mtsamples") -> pd.DataFrame:
    """Load the public MTSamples dataset and apply basic text cleaning."""
    dataset = load_dataset(dataset_name, split="train")
    dataframe = dataset.to_pandas()

    if "Unnamed: 0" in dataframe.columns:
        dataframe = dataframe.rename(columns={"Unnamed: 0": "doc_id"})
    if "doc_id" not in dataframe.columns:
        dataframe.insert(0, "doc_id", range(len(dataframe)))
    if "transcription" not in dataframe.columns:
        raise ValueError("The dataset must contain a 'transcription' column.")

    dataframe = dataframe.dropna(subset=["transcription"]).copy()
    dataframe["transcription"] = dataframe["transcription"].astype(str).str.strip()
    dataframe = dataframe.loc[dataframe["transcription"].ne("")].reset_index(drop=True)

    if "keywords" not in dataframe.columns:
        dataframe["keywords"] = ""
    if "medical_specialty" not in dataframe.columns:
        dataframe["medical_specialty"] = "unknown"

    return dataframe


def build_silver_labeled_dataframe(dataframe: pd.DataFrame, nlp_model) -> pd.DataFrame:
    """Add character-level silver entities and token-level BIO labels."""
    labeled = dataframe.copy()
    silver_entities = []
    bio_tokens = []

    for _, row in tqdm(labeled.iterrows(), total=len(labeled), desc="Generating silver labels"):
        entities = generate_silver_labels(row["transcription"], row.get("keywords", ""), nlp_model)
        silver_entities.append(entities)
        bio_tokens.append(convert_to_bio(row["transcription"], entities))

    labeled["silver_entities"] = silver_entities
    labeled["bio_tokens"] = bio_tokens
    return labeled


def save_prepared_data(dataframe: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Save a portable CSV summary and a pickle preserving BIO tuple structure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = output_dir / "mtsamples_with_bio.pkl"
    csv_path = output_dir / "mtsamples_metadata.csv"

    dataframe.to_pickle(pickle_path)
    metadata_columns = [column for column in ["doc_id", "medical_specialty", "keywords", "transcription"] if column in dataframe]
    dataframe.loc[:, metadata_columns].to_csv(csv_path, index=False)
    return pickle_path, csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default="harishnair04/mtsamples")
    parser.add_argument("--spacy-model", default="en_ner_bc5cdr_md")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading dataset: {args.dataset_name}")
    dataframe = load_and_clean_mtsamples(args.dataset_name)
    print(f"Loaded {len(dataframe):,} non-empty clinical notes.")

    print(f"Loading SciSpaCy model: {args.spacy_model}")
    nlp_model = spacy.load(args.spacy_model)
    labeled = build_silver_labeled_dataframe(dataframe, nlp_model)
    pickle_path, csv_path = save_prepared_data(labeled, args.output_dir)

    print(f"Saved training data to: {pickle_path}")
    print(f"Saved metadata summary to: {csv_path}")


if __name__ == "__main__":
    main()
