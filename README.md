# BERT_MIMIC

Research code for experiments in multi-label ICD-10 classification using MIMIC-IV discharge summaries. The repository contains scripts for data preparation, BERT fine-tuning and inference, bag-of-words baselines, Ollama-based experiments, and evaluation.

> **Research prototype only.** This project is not a medical device and must not be used for diagnosis, treatment, or clinical decision-making.

## Data privacy and access

This public-facing code repository intentionally excludes MIMIC-IV data, discharge notes, row-level train/test data, prediction CSVs, and trained model checkpoints. MIMIC-IV is credentialed data; obtain it through PhysioNet and comply with its current access agreement and data-use terms. Keep all source data and generated patient-level files in a private local workspace.

Do not commit patient or note text, credentials, local environment files, model checkpoints, or derived row-level data. Review aggregate results and model artifacts against the applicable data-use terms before sharing them. Do not send protected notes to external services unless the applicable authorization and data-use terms explicitly permit it.

## Repository map

```text
.
├── Adat.py                           # Prepare detailed (42-label) dataset splits
├── Szakdoga.py                       # Transformer fine-tuning experiment
├── Szakdoga_old.py                   # Earlier training experiment
├── prediction.py                     # Inference using a saved Transformer model
├── bagofwords.py                     # Bag-of-words baseline
├── GPT.py                            # Ollama prediction experiment
├── GPT_top-down.py                   # Hierarchical Ollama prediction experiment
├── statistics_utils.py               # General multilabel metrics
├── statistics_utils_42_to_4.py       # Aggregate detailed labels to four major groups
├── statistics_utils_gate_4_to_42.py  # Gate detailed predictions using major-group predictions
├── Kep.py                            # Plotting/visualization experiment
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Excludes local data, secrets, and generated artifacts
└── README.md
```

The scripts are standalone experiments and currently use file paths and settings defined in the source. They may require adjustment for a local setup. Label configurations differ by script: `Adat.py` uses 42 detailed ICD-10 subcategories, while the active configuration in `Szakdoga.py` uses four major categories (`F`, `G`, `K`, `J`). Check a script's active label list and input paths before running or comparing results.

## Environment setup

Use a supported Python installation and a virtual environment. Install the packages listed in `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Some scripts need additional local setup: the Ollama scripts require an installed/running Ollama service and the configured model; Transformer training/inference may download pretrained weights and requires the local dataset files. Review each script's input paths and configuration before execution. Training can require substantial memory, storage, and processing time.

## Typical experiment flow

1. Obtain and configure access to MIMIC-IV through PhysioNet.
2. Place the authorized data only in the expected private local paths, or update the paths in the scripts.
3. Run `Adat.py` to prepare detailed-label CSV splits, if that is the experiment's intended label setup.
4. Review the active category configuration and data paths in the selected training or prediction script.
5. Run the desired experiment and evaluate locally with the appropriate `statistics_utils*.py` utility.

Generated CSVs and model outputs are excluded from Git by `.gitignore`.

## Dependencies and licensing

`requirements.txt` lists the Python packages used by the scripts. PyTorch installation may need to be selected for the local CPU/GPU environment. Ollama itself is installed separately from Python package requirements.

No license for this project's source code is specified in this repository. Do not interpret the PhysioNet/MIMIC data license as a license for this code or the data; add a source-code license only after confirming the right to do so and choosing appropriate terms.

