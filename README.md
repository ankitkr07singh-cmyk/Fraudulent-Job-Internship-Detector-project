# PS 01: Intelligent Detection of Fraudulent Job & Internship Opportunities

Built for **AI BuildFest 2026 – Round 2** (*Track 01: AI for Trust & Security — Own Your AI: Train a Model That Solves a Real Problem*).

## Overview

Job seekers and students frequently encounter fake job and internship listings promising high pay for minimal work, requesting training/registration/security fees, or routing applicants exclusively to unverified messaging apps.

This repository provides an end-to-end, trainable machine learning + domain-signal system that:
1. **Analyzes** job/internship descriptions, recruiter contact info, salary claims, and application requirements.
2. **Detects** red flags such as upfront payment requests, unrealistic compensation, vague role/company details, urgency tactics, and off-platform chat routing.
3. **Computes** a calibrated **Risk Score (0–100)** and **Risk Level** (`Low Risk`, `Medium Risk`, `High Risk`).
4. **Generates** clear, human-readable explanations of why a posting appears suspicious or legitimate.
5. **Provides** an interactive **Streamlit** web interface to evaluate postings and inspect model metrics.

## Repository Structure

```text
ai-buildfest-ps01-fraud-job-detector/
├── app.py                  # Streamlit web application
├── data/
│   └── sample_jobs.csv     # Labeled sample dataset (genuine & fraudulent postings)
├── models/                 # Generated trained model & evaluation metrics (created by train.py)
├── src/
│   ├── __init__.py
│   ├── features.py         # Text preprocessing & recruitment red-flag feature extraction
│   ├── train.py            # Model training & evaluation pipeline
│   └── predict.py          # Inference, risk scoring & explanation engine
├── tests/
│   └── test_pipeline.py    # Automated tests for training & prediction
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Create a virtual environment & install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the model
```bash
python -m src.train
```
You can also train on your own CSV dataset (must contain `text` and `label` columns where `1` = fraudulent/suspicious and `0` = legitimate):
```bash
python -m src.train --data path/to/your_dataset.csv --output-dir models
```

### 3. Run the web application
```bash
streamlit run app.py
```

### 4. Run unit tests
```bash
python -m unittest discover -s tests -v
```

## Disclaimer
This tool provides automated risk indicators and decision support to help applicants spot common recruitment scam patterns. Always verify opportunities through official company career portals and trusted institutional channels before sharing personal documents or money.
