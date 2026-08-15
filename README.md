# Customer Churn Prediction — Profile / CRM Model V1

End-to-end **machine learning research** for customer churn on the [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) dataset.

This repository packages the full **reproducible pipeline**, **research notebooks (02–09)**, **evaluation reports**, and the **frozen production candidate** (`logistic-v1.2`).

---

## Highlights

| Item | Detail |
|------|--------|
| **Final model** | Elastic-net Logistic Regression **v1.2** |
| **Test PR-AUC** | **0.682** |
| **Test ROC-AUC** | **0.858** |
| **Features** | 67 profile/CRM columns (`churn-features-v1.1.0`) |
| **Status** | Research complete — promotion discipline applied |

Logistic regression beat Random Forest and XGBoost on validation PR-AUC, with faster training and interpretable coefficients.

---

## Repository structure

```
.
├── README.md                 ← You are here
├── RESEARCH_JOURNEY.md       ← Milestone-by-milestone pipeline
├── RESULTS.md                ← Metrics, thresholds, model comparison
├── DATA.md                   ← How to obtain the IBM Telco dataset
├── pyproject.toml            ← Installable Python packages (Profile track)
├── configs/models/           ← Hyperparameters per algorithm
├── packages/                 ← Production pipeline code (not notebook logic)
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── model_training/
│   ├── decision_policy/
│   ├── explainability/
│   ├── model_hardening/
│   └── model_optimization/
├── research/notebooks/       ← Notebooks 02–09 (evidence & runbooks)
├── models/
│   ├── logistic-v1.2/        ← ★ Frozen production candidate (model.joblib)
│   ├── model_registry.json   ← Notebook 04 four-model comparison
│   └── logistic/             ← V1 baseline metrics + threshold policy
├── reports/                  ← Human-readable milestone evidence
├── plots/                    ← ROC, PR, confusion, comparison charts
├── docs/                     ← Feature spec + milestone reports
└── datasets/
    ├── raw/ibm_telco/metadata.json   ← Checksum only (CSV not included)
    └── governance/                   ← Model status metadata
```

---

## Quick start

### 1. Clone and install

```bash
git clone <your-repo-url>
cd CustomerR-github   # or your repo folder name
python3.11+ -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Apple Silicon, XGBoost may require: `brew install libomp`

### 2. Download data

The raw Telco CSV is **not** in this repo (licensing). See **[DATA.md](DATA.md)**.

```bash
./scripts/download_data.sh
```

### 3. Run the pipeline

```bash
run-preprocessing-v1
run-feature-engineering-v1
run-model-training-v1
run-churn-decision-v1
run-model-hardening-v1-1
run-logistic-tuning-v1-2
```

Or follow notebooks **02 → 09** in order.

### 4. Load the frozen model

```python
import joblib
model = joblib.load("models/logistic-v1.2/model.joblib")
# Requires feature matrix from datasets/features/churn_features_v1_1/
# See models/logistic-v1.2/inference_contract.json for column order
```

---

## Research journey (summary)

| Notebook | Milestone |
|----------|-----------|
| 02 | Preprocessing — clean data, stratified 70/15/15 split |
| 03 | Feature engineering — 46 business features |
| 04 | Train Dummy, Logistic, RF, XGBoost — **Logistic wins** |
| 05 | Threshold (0.24 business utility), calibration, SHAP |
| 06 | Feature hardening — 78 → 67 columns |
| 07 | Hyperparameter tuning → **logistic-v1.2 promoted** |
| 08–09 | Extra FE / imbalance experiments — **not promoted** |

Full detail: **[RESEARCH_JOURNEY.md](RESEARCH_JOURNEY.md)**

---

## Results snapshot

See **[RESULTS.md](RESULTS.md)** for full tables.

**Production model (test set, n=1,057):**

- PR-AUC: **0.682**
- ROC-AUC: **0.858**
- Top 20% capacity policy: **~69% precision**, **~53% recall**

**Model comparison (notebook 04, validation PR-AUC):**

| Algorithm | val PR-AUC |
|-----------|----------:|
| Logistic | **0.639** |
| Random Forest | 0.637 |
| XGBoost | 0.632 |
| Dummy | 0.267 |

---

## What is intentionally excluded

This public repo does **not** include:

- Raw `Telco-Customer-Churn.csv` (download separately — see DATA.md)
- Generated parquet datasets (rebuilt by running the pipeline)
- Random Forest `model.joblib` (~21 MB; metrics JSON included instead)
- API / frontend product stack, KKBox behavior track, secrets (`.env`)
- Personal paths, private runtime bundles, or OpenAI keys

See **[PUBLIC_RELEASE_CHECKLIST.md](PUBLIC_RELEASE_CHECKLIST.md)** before pushing.

---

## Tests

```bash
pytest packages/preprocessing/tests packages/feature_engineering/tests \
       packages/model_training/tests packages/decision_policy/tests \
       packages/explainability/tests -q
```

---

## License

MIT License — see [LICENSE](LICENSE). IBM Telco dataset terms are separate; verify before redistributing the CSV.

---

## Disclaimer

Model outputs reflect **statistical association** with churn from CRM/profile fields — not causal retention effects. Not validated on live campaigns. Sensitive attributes (`gender`, `senior_citizen`) are excluded from the feature matrix by design.
