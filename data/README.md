# Data policy

This repository intentionally does **not** include downloaded MTSamples records, processed BIO labels, trained model weights, or any other large generated files.

The preparation script downloads the public dataset at runtime through the Hugging Face `datasets` library. Before using any external dataset, verify its license, terms of use, and any relevant data-governance requirements.

Generated files are written locally to `data/processed/` and are excluded from Git by `.gitignore`.
