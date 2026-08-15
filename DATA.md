# Data setup — IBM Telco Customer Churn

The **raw CSV is not included** in this public repository. You must download it before running the pipeline.

---

## Source

- **Dataset:** IBM Telco Customer Churn  
- **Official source:** https://github.com/IBM/telco-customer-churn-on-icp4d  
- **File:** `Telco-Customer-Churn.csv`  
- **Rows:** 7,043 customers  

Verify licensing/terms before redistributing the CSV yourself.

---

## Quick download

From the project root:

```bash
./scripts/download_data.sh
```

This creates:

```
datasets/raw/ibm_telco/
├── Telco-Customer-Churn.csv
└── metadata.json    ← SHA-256 checksum for integrity checks
```

---

## Manual download

1. Download `Telco-Customer-Churn.csv` from the IBM repository above.
2. Place it at: `datasets/raw/ibm_telco/Telco-Customer-Churn.csv`
3. Ensure `datasets/raw/ibm_telco/metadata.json` exists (included in this repo).

**Expected checksum (SHA-256):**

```
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

Preprocessing verifies this checksum before and after the run.

---

## Generated data (not in repo)

Running the pipeline creates:

| Stage | Output path |
|-------|-------------|
| Preprocessing | `datasets/processed/preprocessing_v1/` |
| Feature engineering v1 | `datasets/features/churn_features_v1/` |
| Feature engineering v1.1 | `datasets/features/churn_features_v1_1/` |

These are **rebuilt locally** — do not commit parquets to a public repo unless you have confirmed license terms.

---

## Split policy

- **Train:** 70% (4,929 customers)  
- **Validation:** 15% (1,057)  
- **Test:** 15% (1,057)  
- **Stratified** on churn, **random_state=42**  
- Splits are frozen in preprocessing — never re-shuffled in later notebooks  
