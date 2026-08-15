# Public release checklist

Review **before** `git push` to a public GitHub repository.

## Excluded (verify absent)

- [ ] `.env` / API keys / tokens (`sk-proj-`, `OPENAI_API_KEY`, passwords)
- [ ] Raw `Telco-Customer-Churn.csv` (unless you confirmed IBM redistribution terms)
- [ ] `*.parquet` bulk datasets (regenerate locally)
- [ ] Random Forest `model.joblib` (~21 MB — metrics JSON included instead)
- [ ] Personal machine paths in notebooks (search for `/Users/`)
- [ ] Private runtime bundles, KKBox data, behavior track code
- [ ] `tmp/`, `.venv/`, `node_modules/`

## Included (verify present)

- [x] Profile ML packages (`packages/preprocessing` … `model_optimization`)
- [x] Notebooks 02–09
- [x] Frozen model `models/logistic-v1.2/model.joblib`
- [x] Metrics, reports, plots, governance metadata
- [x] `metadata.json` with checksum (no CSV)

## Secret scan (run from repo root)

```bash
rg -i 'sk-proj-|OPENAI_API_KEY|api_key\s*=' . --glob '!.git'
rg '/Users/' . --glob '!.git'
```

Both should return **no matches** (or only this checklist file).

## Optional before push

- [ ] Choose/update `LICENSE` copyright name
- [ ] Rename repo folder (e.g. `customer-churn-telco-ml`)
- [ ] Add GitHub topics: `churn-prediction`, `scikit-learn`, `feature-engineering`
- [ ] Clear large notebook outputs if desired: `jupyter nbconvert --clear-output research/notebooks/*.ipynb`

## After push

Others can:

1. Clone repo  
2. `./scripts/download_data.sh`  
3. `pip install -e ".[dev]"`  
4. Run pipeline or notebooks 02–09  
