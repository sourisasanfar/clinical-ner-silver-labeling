# Clinical NER with Silver Labels and Context-Aware Post-Processing

A reproducible clinical natural-language processing project that trains a token-classification model to extract **symptoms**, **medications**, and **keywords** from clinical-note text. The workflow combines:

- **SciSpaCy** entity recognition and note keywords to create weak/silver labels;
- **BIO tagging** for token-level named entity recognition (NER);
- **ClinicalBERT** fine-tuning through Hugging Face Transformers;
- **medspaCy** assertion context to identify predicted entities that are negated or historical.

> **Important evaluation note:** Training and evaluation labels are silver labels generated automatically from SciSpaCy and keywords. Therefore, the evaluation F1 measures agreement with this weak-labeling process on held-out records; it is **not** a clinical-performance estimate against expert-annotated gold labels.

## Project structure

```text
clinical-ner-silver-labeling/
├── configs/
│   └── training_config.yaml       # Model and training settings
├── data/
│   ├── raw/                       # Local-only; ignored by Git
│   ├── processed/                 # Generated locally; ignored by Git
│   └── README.md                  # Data and governance note
├── models/                        # Generated checkpoints; ignored by Git
├── notebooks/
│   └── 01_clinical_ner_pipeline.ipynb
├── src/
│   ├── silver_labeling.py         # Silver-label and BIO utilities
│   ├── data_preparation.py        # Download and prepare public data
│   ├── dataset.py                 # Token-label alignment dataset
│   ├── metrics.py                 # Entity-level evaluation metrics
│   ├── train.py                   # ClinicalBERT fine-tuning entry point
│   ├── context.py                 # medspaCy assertion-context handling
│   └── inference.py               # Context-aware model inference
├── tests/
│   └── test_silver_labeling.py
├── requirements.txt
├── .gitignore
└── LICENSE
```

## What changed from the original Colab export

- Replaced notebook-only `!pip install` lines with a reproducible `requirements.txt`.
- Removed Colab metadata, Google Drive paths, and saved notebook outputs.
- Split one long script into focused, reusable modules.
- Used project-relative paths instead of `/content/drive/...`.
- Added a configuration file, tests, documentation, and Git ignore rules.
- Corrected context post-processing: predicted entity phrases are inserted into a fresh medspaCy target matcher before assertion status is computed. The status is then matched back to each prediction by character offsets.
- Added clear limits on what the silver-label metrics mean.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the SciSpaCy clinical entity model used by the labeling step:

```bash
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
```

## Run the pipeline

### 1. Create silver labels

This downloads the public MTSamples dataset at runtime, cleans the text, generates silver spans, converts them to BIO labels, and saves local artifacts under `data/processed/`.

```bash
python -m src.data_preparation
```

### 2. Fine-tune ClinicalBERT

```bash
python -m src.train
```

The model checkpoint and evaluation metrics are saved to `models/clinical_ner_model/`.

### 3. Run inference with context filtering

```bash
python -m src.inference \
  --model-dir models/clinical_ner_model \
  --text "The patient denies chest pain but reports nausea."
```

The output includes each predicted entity's label, character span, negation flag, historical flag, and final `active` status.

## Notebook

The cleaned notebook in `notebooks/01_clinical_ner_pipeline.ipynb` is a guided, presentation-ready version of the same workflow. It does not execute data preparation or model training by default, which prevents accidental large downloads or lengthy training runs when someone opens it.

## Reproducibility and limitations

- The split is deterministic through `random_seed: 42` in `configs/training_config.yaml`.
- Notes longer than the model's maximum sequence length are truncated during training and inference. A production version should use chunking with overlap.
- Keyword matching and SciSpaCy recognition can introduce noise and label bias.
- The model should not be used for clinical decision-making without expert-annotated evaluation, error analysis, clinical governance, and appropriate validation.
- This repository excludes downloaded datasets and model checkpoints. Review the external dataset's license, permitted use, and data-governance conditions before running the pipeline.

## Suggested next improvements

1. Create a manually annotated gold-standard test set.
2. Compare silver-label and gold-label performance.
3. Add long-note chunking with offset-aware entity merging.
4. Add experiment tracking and a model card.
5. Add precision/recall and per-entity-type error analysis.

## License

This repository is released under the MIT License. See `LICENSE`.
