# Feature Engineering Specification — IBM Telco Customer Churn

**Document ID:** `churn-features-v1.0.0`  
**Status:** **Implemented — Feature Engineering V1**  
**Input:** `datasets/processed/preprocessing_v1/{train,validation,test}.parquet` (immutable)  
**Output:** `datasets/features/churn_features_v1/`  
**Target column:** `churn` (0/1)  
**Last updated:** 2026-07-18  

> **Scope:** Authoritative feature specification for V1. Implementation: `packages/feature_engineering/`.  
> Run: `python -m feature_engineering.run`. No model training in this milestone.

---

## V1 Feature Catalog (implemented)

All features below are included in `churn-features-v1.0.0`.  
**Fitting:** Only `monthly_charge_bucket`, `monthly_charge_percentile`, and `high_charge_*` thresholds use **train-only** quantiles (`33rd`, `66th`, `75th` percentiles of `monthly_charges`).

| Feature | Family | Formula (summary) | Type | Leakage |
|---------|--------|-------------------|------|---------|
| `is_new_customer` | lifecycle | `tenure <= 6` | int 0/1 | none |
| `is_early_stage_customer` | lifecycle | `7 <= tenure <= 12` | int 0/1 | none |
| `is_established_customer` | lifecycle | `13 <= tenure <= 48` | int 0/1 | none |
| `is_loyal_customer` | lifecycle | `tenure >= 49` | int 0/1 | none |
| `tenure_bucket` | lifecycle | `{0:new,1:early,2:established,3:loyal}` | int 0-3 | none |
| `tenure_log` | lifecycle | `log1p(tenure)` | float | none |
| `is_month_to_month` | contract | OHE `contract_Month-to-month` | int 0/1 | none |
| `is_one_year_contract` | contract | OHE `contract_One year` | int 0/1 | none |
| `is_two_year_contract` | contract | OHE `contract_Two year` | int 0/1 | none |
| `is_long_term_contract` | contract | same as two-year | int 0/1 | none |
| `contract_commitment_score` | contract | M2M=0, 1yr=1, 2yr=2 | int 0-2 | none |
| `is_automatic_payment` | payment | credit-card auto OR bank auto | int 0/1 | none |
| `is_electronic_check` | payment | OHE electronic check | int 0/1 | none |
| `payment_friction_score` | payment | electronic=1.0, mailed=0.5, else 0 | float | none |
| `monthly_charge_bucket` | billing | train quantiles → low/med/high | int 0-2 | **train fit** |
| `monthly_charge_percentile` | billing | ECDF vs sorted train charges | float 0-1 | **train fit** |
| `total_charge_per_tenure` | billing | `total_charges / max(tenure,0)` → 0 if tenure=0 | float | none |
| `high_charge_new_customer` | billing | `monthly >= q75_train & tenure<=6` | int 0/1 | **train fit** |
| `high_charge_month_to_month` | billing | `monthly >= q75_train & M2M` | int 0/1 | **train fit** |
| `monthly_charge_to_total_charge_ratio` | billing | safe `monthly/total` | float | none |
| `addon_count` | services | sum of 6 `*_enabled` flags | int 0-6 | none |
| `addon_adoption_ratio` | services | `addon_count / has_internet_service` (0 if no internet) | float | none |
| `has_no_addons` | services | `addon_count == 0` | int 0/1 | none |
| `has_single_addon` | services | `addon_count == 1` | int 0/1 | none |
| `has_many_addons` | services | `addon_count >= 3` | int 0/1 | none |
| `is_fully_bundled` | services | `addon_count == 6` | int 0/1 | none |
| `missing_security_support_count` | services | `(1-sec) + (1-tech)` | int 0-2 | none |
| `is_fiber_customer` | internet risk | OHE fiber | int 0/1 | none |
| `fiber_without_online_security` | internet risk | fiber & ~security | int 0/1 | none |
| `fiber_without_tech_support` | internet risk | fiber & ~tech | int 0/1 | none |
| `fiber_without_security_or_support` | internet risk | fiber & ~(sec & tech) | int 0/1 | none |
| `internet_without_security` | internet risk | has internet & ~sec | int 0/1 | none |
| `internet_without_tech_support` | internet risk | has internet & ~tech | int 0/1 | none |
| `risk_m2m_electronic_check` | interaction | M2M & electronic check | int 0/1 | none |
| `risk_new_customer_month_to_month` | interaction | tenure<=6 & M2M | int 0/1 | none |
| `risk_new_customer_high_charge` | interaction | tenure<=6 & high charge | int 0/1 | none |
| `risk_fiber_m2m` | interaction | fiber & M2M | int 0/1 | none |
| `risk_fiber_m2m_electronic_check` | interaction | fiber & M2M & electronic | int 0/1 | none |
| `risk_high_charge_without_support` | interaction | high charge & ~(sec&tech) | int 0/1 | none |
| `has_partner` | stability | OHE partner_Yes | int 0/1 | none |
| `has_dependents` | stability | OHE dependents_Yes | int 0/1 | none |
| `household_stability_score` | stability | partner + dependents (proxy) | int 0-2 | none |
| `no_partner_no_dependents` | stability | ~partner & ~dependents | int 0/1 | none |
| `historical_revenue_proxy` | value | `total_charges` (not true LTV) | float | none |
| `monthly_revenue_at_risk_proxy` | value | `monthly * (1 - loyal_flag)` | float | none |
| `tenure_charge_interaction` | value | `tenure * monthly_charges` | float | none |

**Excluded from model matrix:** `customer_id`, `churn`, `gender`, `senior_citizen` (preserved in output splits).

---

## Historical design notes (EDA phase)

The sections below retain original EDA research that informed V1 thresholds.

---

Raw columns alone under-specify customer risk. Churn is driven by **commitment**, **lifecycle stage**, **service value perception**, **billing friction**, and **interaction effects** (e.g. month-to-month + manual payment + premium internet without security).

This specification:

1. Researches every raw column in the frozen dataset
2. Proposes engineered features with business rationale
3. Groups features into logical families
4. Estimates relative predictive value (Tier 1 / 2 / 3)
5. Defines naming, null semantics, and output contract for implementation

**Design principle (from platform context pack):**  
Describe customer state deterministically in `datasets/features/`. ML consumes flat, null-safe features — never recomputes structure from raw in training.

---

## 2. Dataset Context

| Property | Value |
|----------|-------|
| Rows | 7,043 |
| Columns | 21 (19 predictors + 1 ID + 1 target) |
| Class balance | No 73.5% · Yes 26.5% |
| Missing values | 11 blank `TotalCharges` (all `tenure = 0`) |
| Duplicates | 0 |
| Observation type | **Cross-sectional snapshot** — one row per customer at end of observation window |

### Implications for feature design

- No per-customer time series → no lag/rolling window features unless external history is added later
- `tenure` is **months already retained** — strongest lifecycle signal
- `TotalCharges` ≈ cumulative spend; for `tenure = 0`, treat as `0` or `MonthlyCharges` in **processed** layer (documented, not applied to raw)
- `customerID` is an identifier — **excluded** from features
- `Churn` is the target — **excluded** from features

---

## 3. Raw Column Research

### 3.1 Identifiers & Target (excluded from features)

| Column | Type | Research notes | Feature use |
|--------|------|----------------|-------------|
| `customerID` | string | 7,043 unique values, no blanks | **Exclude** — join key only |
| `Churn` | categorical | Yes 26.5%, No 73.5% | **Target only** |

---

### 3.2 Demographics & Household

| Column | Type | Distribution | Churn rate (univariate) | Research notes |
|--------|------|--------------|-------------------------|----------------|
| `gender` | binary | Male 50.5%, Female 49.5% | Male 26.2%, Female 26.9% | Near-identical churn — weak standalone signal; may interact with household features |
| `SeniorCitizen` | binary | 0: 83.8%, 1: 16.2% | 0: 23.6%, 1: **41.7%** | Strong univariate lift; often correlates with contract type and payment method |
| `Partner` | binary | No 51.7%, Yes 48.3% | No **33.0%**, Yes 19.7% | Household stability proxy — singles churn more |
| `Dependents` | binary | No 70.0%, Yes 30.0% | No **31.3%**, Yes 15.5% | Family lock-in effect — dependents reduce churn |

**Domain insight:** Telco churn literature consistently shows **household composition** affects switching cost and need stability. Partner/dependents create implicit switching friction.

---

### 3.3 Lifecycle — Tenure

| Column | Type | Distribution | Churn by bucket | Research notes |
|--------|------|--------------|-----------------|----------------|
| `tenure` | numeric (0–72) | mean 32.4 months | 0–6 mo: **52.9%** · 7–12: 35.9% · 13–24: 28.7% · 25–48: 20.4% · 49+: **9.5%** | Strongest numeric signal. Early tenure = onboarding/honeymoon failure; long tenure = loyalty |

**Domain insight:** The first 6 months are a **critical churn window**. Tenure is non-linear — bucketed and log-transform features capture this better than raw months alone.

---

### 3.4 Contract & Commitment

| Column | Type | Distribution | Churn rate | Research notes |
|--------|------|--------------|------------|----------------|
| `Contract` | categorical | M2M 55.0%, Two year 24.1%, One year 20.9% | M2M **42.7%** · One year 11.3% · Two year **2.8%** | Dominant predictor class. Contract = explicit switching cost |

**Domain insight:** Month-to-month customers are **deliberately uncommitted**. Contract type is often the single best churn feature in this dataset.

---

### 3.5 Billing & Revenue

| Column | Type | Distribution | Churn signal | Research notes |
|--------|------|--------------|--------------|----------------|
| `MonthlyCharges` | numeric | $18.25–$118.75, mean $64.76 | Churned avg **$74.44** vs retained **$61.27** | Higher payers churn more — price sensitivity or over-paying for unused services |
| `TotalCharges` | numeric | $18.80–$8,684.80, mean $2,283; **11 missing** | Missing only when tenure=0 | Lifetime value proxy. `avg_monthly_spend = TotalCharges / tenure` captures billing consistency |

**Domain insight:** High monthly charges without perceived value (especially on Fiber without security add-ons) correlate with dissatisfaction churn.

---

### 3.6 Payment Friction

| Column | Type | Distribution | Churn rate | Research notes |
|--------|------|--------------|------------|----------------|
| `PaymentMethod` | categorical | Electronic check 33.6%, Mailed check 22.9%, Bank transfer 21.9%, Credit card 21.6% | Electronic check **45.3%** · Mailed 19.1% · Auto-pay ~16% | Manual payment = less embedded, easier to leave |
| `PaperlessBilling` | binary | Yes 59.2%, No 40.8% | Yes **33.6%**, No 16.3% | Surprisingly higher churn with paperless — likely confounded with M2M + electronic check segment |

**Domain insight:** **Automatic payment** is a retention mechanic (lower friction to stay). Electronic check customers are highest-risk payers.

---

### 3.7 Core Connectivity

| Column | Type | Distribution | Churn rate | Research notes |
|--------|------|--------------|------------|----------------|
| `PhoneService` | binary | Yes 90.3%, No 9.7% | Yes 26.7%, No 24.9% | Weak direct signal — most customers have phone |
| `MultipleLines` | 3-level | No 48.1%, Yes 42.2%, No phone 9.7% | Yes 28.6%, No 25.0% | Slight lift for multi-line; encodes household phone usage |
| `InternetService` | categorical | Fiber 44.0%, DSL 34.4%, No 21.7% | Fiber **41.9%** · DSL 19.0% · No **7.4%** | Fiber has highest churn — price/expectation gap vs DSL/basic |

**Domain insight:** Fiber customers pay more and expect more. Without support/security add-ons, Fiber becomes a **high-churn premium segment**.

---

### 3.8 Internet Add-on Services

Each add-on is Yes / No / No internet service. Churn rates below are for **Yes vs No** (excluding No internet service rows).

| Column | Yes % | Churn if Yes | Churn if No | Research notes |
|--------|-------|--------------|-------------|----------------|
| `OnlineSecurity` | 28.7% | **14.6%** | **41.8%** | Strongest add-on signal — security = trust/stickiness |
| `OnlineBackup` | 34.5% | 21.5% | 39.9% | Moderate — bundled value perception |
| `DeviceProtection` | 34.4% | 22.5% | 39.1% | Moderate — insurance-like stickiness |
| `TechSupport` | 29.0% | **15.2%** | **41.6%** | Strong — support reduces frustration churn |
| `StreamingTV` | 38.4% | 30.1% | 33.5% | Weak — entertainment, low differentiation |
| `StreamingMovies` | 38.8% | 29.9% | 33.7% | Weak — similar to StreamingTV |

**Add-on count pattern (internet customers):**

| Add-ons subscribed | Customers | Churn rate |
|--------------------|-----------|------------|
| 0 | 2,219 | 21.4% |
| 1 | 966 | **45.8%** |
| 2 | 1,033 | 35.8% |
| 3 | 1,118 | 27.4% |
| 4 | 852 | 22.3% |
| 5 | 571 | 12.4% |
| 6 | 284 | **5.3%** |

**Domain insight:** Single add-on may indicate **minimal engagement without full bundle value**. Six add-ons = highly embedded customer. Non-linear relationship → count + bundle flags, not just individual dummies.

---

## 4. Proposed Feature Families

Features follow naming convention: `{family}_{metric}` (snake_case, lowercase).  
Missing values → `null`, never `0` unless zero is semantically valid.

---

### Family A — `tenure_*` (Lifecycle)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `tenure_months` | int | raw `tenure` | Baseline lifecycle position |
| `tenure_bucket_code` | int | 0=0–6, 1=7–12, 2=13–24, 3=25–48, 4=49+ | Captures non-linear churn decay |
| `tenure_is_new_customer` | bool | tenure ≤ 6 | Flags critical early churn window (52.9% churn) |
| `tenure_is_mature` | bool | tenure ≥ 49 | Flags loyal segment (9.5% churn) |
| `tenure_log1p` | float | log(1 + tenure) | Compresses scale for linear models |
| `tenure_data_sufficient` | bool | always true if tenure present | Platform consistency flag |

**Expected value:** **Tier 1**

---

### Family B — `contract_*` (Commitment)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `contract_month_to_month` | bool | Contract == Month-to-month | 42.7% churn vs 2.8% two-year |
| `contract_one_year` | bool | Contract == One year | Intermediate commitment |
| `contract_two_year` | bool | Contract == Two year | Strongest retention contract |
| `contract_commitment_score` | float | M2M=0.0, One year=0.5, Two year=1.0 | Ordered commitment for linear models |
| `contract_is_short_term` | bool | M2M only | Explicit high-risk flag |

**Expected value:** **Tier 1**

---

### Family C — `billing_*` (Monetization)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `billing_monthly_charges` | float | raw | Absolute spend level |
| `billing_total_charges` | float | raw or 0 if tenure=0 | Lifetime spend |
| `billing_avg_monthly_spend` | float | TotalCharges / max(tenure, 1) | Normalized spend — separates heavy users from new |
| `billing_charge_tier_code` | int | quartile of MonthlyCharges (0–3) | Non-linear price sensitivity |
| `billing_is_high_monthly` | bool | MonthlyCharges > Q3 (~$75) | Premium price segment |
| `billing_monthly_to_avg_ratio` | float | MonthlyCharges / avg_monthly_spend | Detects recent price increases vs history |
| `billing_total_charges_missing` | bool | TotalCharges was blank | New customer flag (tenure=0 cohort) |

**Expected value:** **Tier 2** (Tier 1 when combined with internet tier)

---

### Family D — `payment_*` (Friction & Autopay)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `payment_electronic_check` | bool | PaymentMethod == Electronic check | 45.3% churn — highest payment risk |
| `payment_mailed_check` | bool | Mailed check | Manual, lower autopay embedding |
| `payment_automatic` | bool | Bank transfer or Credit card (automatic) | ~16% churn — sticky payment |
| `payment_is_manual` | bool | Electronic or Mailed check | Composite friction flag |
| `payment_paperless_billing` | bool | PaperlessBilling == Yes | Billing channel (use with interaction features) |
| `payment_friction_score` | float | manual=1.0, mailed=0.5, automatic=0.0 | Ordered friction proxy |

**Expected value:** **Tier 1** (`payment_electronic_check`, `payment_automatic`)

---

### Family E — `connectivity_*` (Core Services)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `connectivity_has_phone` | bool | PhoneService == Yes | Basic connectivity |
| `connectivity_has_internet` | bool | InternetService != No | Internet subscriber |
| `connectivity_internet_fiber` | bool | Fiber optic | Highest churn internet tier (41.9%) |
| `connectivity_internet_dsl` | bool | DSL | Mid-tier retention |
| `connectivity_internet_none` | bool | No internet | Lowest churn (7.4%) — phone-only loyalists |
| `connectivity_has_multiple_lines` | bool | MultipleLines == Yes | Household phone complexity |
| `connectivity_internet_tier_code` | int | None=0, DSL=1, Fiber=2 | Ordered service tier |

**Expected value:** **Tier 1** (`connectivity_internet_fiber`, `connectivity_internet_none`)

---

### Family F — `addon_*` (Service Portfolio)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `addon_online_security` | bool | OnlineSecurity == Yes | 14.6% vs 41.8% churn |
| `addon_online_backup` | bool | OnlineBackup == Yes | Bundle stickiness |
| `addon_device_protection` | bool | DeviceProtection == Yes | Insurance-like retention |
| `addon_tech_support` | bool | TechSupport == Yes | 15.2% vs 41.6% churn |
| `addon_streaming_tv` | bool | StreamingTV == Yes | Weak standalone |
| `addon_streaming_movies` | bool | StreamingMovies == Yes | Weak standalone |
| `addon_count` | int | count of Yes across 6 add-ons | Non-linear embedding (0→1 spike, 6→5.3%) |
| `addon_has_streaming_bundle` | bool | both StreamingTV and StreamingMovies | Entertainment bundle |
| `addon_has_protection_bundle` | bool | security + backup + device protection | Trust bundle |
| `addon_has_support_security` | bool | tech support + online security | Support/trust combo |
| `addon_data_sufficient` | bool | has internet service | False for phone-only — add-ons N/A |

**Expected value:** **Tier 1** (`addon_online_security`, `addon_tech_support`, `addon_count`) · Tier 3 for streaming

---

### Family G — `household_*` (Demographics)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `household_senior_citizen` | bool | SeniorCitizen == 1 | 41.7% churn univariate |
| `household_has_partner` | bool | Partner == Yes | Reduces churn (19.7%) |
| `household_has_dependents` | bool | Dependents == Yes | Strong retention (15.5%) |
| `household_family_size_proxy` | int | partner + dependents + 1 | Household size approximation |
| `household_is_single_no_deps` | bool | no partner and no dependents | Highest household churn segment |
| `household_gender_female` | bool | gender == Female | Weak — included for completeness |
| `household_data_sufficient` | bool | always true | Consistency flag |

**Expected value:** **Tier 2** (partner/dependents) · **Tier 3** (gender)

---

### Family H — `risk_*` (Interaction / Composite)

Cross-features encoding known high-churn **segments** discovered in univariate analysis.

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `risk_m2m_and_electronic_check` | bool | M2M + Electronic check | **53.7% churn** (1,850 customers) |
| `risk_fiber_no_security` | bool | Fiber + OnlineSecurity == No | **49.4% churn** (2,257 customers) |
| `risk_new_and_m2m` | bool | tenure ≤ 6 + M2M | Onboarding + no commitment |
| `risk_high_charge_fiber` | bool | Fiber + MonthlyCharges > Q3 | Premium dissatisfied segment |
| `risk_single_addon` | bool | addon_count == 1 | 45.8% churn — partial engagement |
| `risk_no_autopay_m2m` | bool | M2M + manual payment | Compound friction |
| `risk_score` | float | weighted sum of risk flags (0–1) | Single composite for scoring models |

**Expected value:** **Tier 1** — interaction features often outperform raw dummies in tree models and encode business playbooks

---

### Family I — `engagement_*` (Embedding Proxies)

| Feature | Type | Derivation | Why it helps prediction |
|---------|------|------------|-------------------------|
| `engagement_service_count` | int | phone + internet + multi-line + add-ons | Breadth of relationship |
| `engagement_is_fully_embedded` | bool | two-year contract + automatic payment + addon_count ≥ 3 | Lowest-risk archetype |
| `engagement_is_minimalist` | bool | phone-only OR internet with 0 add-ons | Low switching cost profile |
| `engagement_tenure_x_addons` | float | tenure × addon_count | Loyalty × depth interaction |

**Expected value:** **Tier 2**

---

## 5. Predictive Value Estimate Summary

Based on univariate churn rates, domain literature, and known interaction segments in this dataset.

### Tier 1 — Highest expected predictive value

| Rank | Feature(s) | Rationale |
|------|------------|-----------|
| 1 | `contract_*` | 42.7% vs 2.8% churn spread — largest single factor |
| 2 | `tenure_*` especially `tenure_is_new_customer`, `tenure_bucket_code` | 52.9% early churn vs 9.5% mature |
| 3 | `connectivity_internet_fiber` / tier | 41.9% fiber churn vs 7.4% no internet |
| 4 | `payment_electronic_check`, `payment_automatic` | 45.3% vs ~16% autopay |
| 5 | `addon_online_security`, `addon_tech_support` | ~15% vs ~42% churn |
| 6 | `risk_m2m_and_electronic_check`, `risk_fiber_no_security` | Pre-validated high-churn segments >49% |
| 7 | `addon_count` | Strong non-linear embedding signal |

### Tier 2 — Moderate value / context enrichers

| Feature(s) | Rationale |
|------------|-----------|
| `household_has_partner`, `household_has_dependents` | 15–20 point churn spread |
| `billing_monthly_charges`, `billing_is_high_monthly` | $13 avg difference churned vs retained |
| `billing_avg_monthly_spend` | Normalizes new vs long-term customers |
| `addon_device_protection`, `addon_online_backup` | Moderate univariate lift |
| `household_senior_citizen` | 41.7% churn but may overlap with contract/payment |
| `payment_paperless_billing` | Confounded — useful only in interactions |
| `engagement_*` composites | Summarize relationship depth |

### Tier 3 — Low standalone value (keep for completeness / interactions)

| Feature(s) | Rationale |
|------------|-----------|
| `household_gender_female/male` | <1 point churn difference |
| `connectivity_has_phone` | 90%+ prevalence, minimal spread |
| `addon_streaming_tv`, `addon_streaming_movies` | ~3 point spread |
| `connectivity_has_multiple_lines` | Small incremental lift |

---

## 6. Feature Output Contract

Implementation phase must produce artifacts in `datasets/features/` conforming to:

```yaml
FeatureSnapshot:
  dataset_name: "IBM Telco Customer Churn"
  feature_schema_version: "churn-features-v1.0"
  source_checksum: "<sha256 from metadata.json>"
  row_count: 7043
  features:
    customerID: "<preserved for join only — excluded from model matrix>"
    tenure_months: 12
    contract_commitment_score: 0.0
    risk_fiber_no_security: true
    billing_total_charges_missing: false
    # ... all engineered features
  metadata:
    enabled_families: [tenure, contract, billing, payment, connectivity, addon, household, risk, engagement]
    generated_at: "<ISO timestamp>"
    raw_frozen: true
```

### Null semantics (non-negotiable)

| Situation | Value |
|-----------|-------|
| Phone-only customer — add-on features | `addon_*` = `null`, `addon_data_sufficient` = false |
| TotalCharges missing (tenure=0) | `billing_total_charges_missing` = true; imputed values only in derived floats, flagged |
| No internet — internet tier | `connectivity_internet_tier_code` = 0, not null |
| Invalid / unknown category | `null` + warning in metadata |

### Excluded from model training matrix

- `customerID`
- `Churn` (target)
- Any feature with `_data_sufficient` = false (optional masking strategy — document in modeling phase)

---

## 7. Feature Count Summary

| Family | Prefix | Proposed features |
|--------|--------|-------------------|
| Lifecycle | `tenure_` | 6 |
| Commitment | `contract_` | 5 |
| Billing | `billing_` | 7 |
| Payment | `payment_` | 6 |
| Connectivity | `connectivity_` | 7 |
| Add-ons | `addon_` | 11 |
| Household | `household_` | 7 |
| Risk interactions | `risk_` | 7 |
| Engagement | `engagement_` | 4 |
| **Total engineered** | | **60 features** |

Plus `customerID` (join key) and target `Churn` kept separate.

---

## 8. Implementation Notes (for next phase — do not start now)

When implementation begins:

1. **Read** from frozen `datasets/raw/ibm_telco/` only
2. **Write** to `datasets/features/ibm_telco/` (never modify raw)
3. **Verify** output row count = 7,043 and checksum matches metadata
4. **Register** features in `FEATURE_DEFINITIONS` (per context pack) when API/GUI exists
5. **Unit test** deterministic output: same raw input → same feature row
6. **Document** imputation rule for 11 `TotalCharges` nulls in processed layer first, then derive billing features

### Processing order (planned)

```
raw (frozen)
  → processed (cleaning: type coercion, TotalCharges imputation, categorical encoding prep)
  → features (this specification)
  → training (splits, target encoding — future phase)
```

---

## 9. Known Limitations

1. **Cross-sectional data** — no sequential behavior (calls, complaints, usage GB)
2. **PaperlessBilling paradox** — likely confounded; do not interpret causally without interaction terms
3. **Single add-on spike** — may reflect "picked one upsell, didn't adopt bundle" segment; validate in modeling
4. **No external validation set** yet — tier rankings based on univariate EDA; mutual information / SHAP may reorder in modeling phase
5. **Class imbalance** 26.5% churn — modeling phase needs stratified splits / appropriate metrics (precision-recall, AUC-PR)

---

## 10. Definition of Done — Design Phase

- [x] Every raw column researched
- [x] Engineered features proposed with rationale
- [x] Features grouped into 9 logical families
- [x] Predictive value tiers estimated (Tier 1 / 2 / 3)
- [x] Naming convention and null semantics defined
- [x] Output contract specified
- [ ] User review and approval
- [ ] Implementation phase (explicitly out of scope)

---

## Appendix A — Quick Reference: Raw → Primary Family Mapping

| Raw column | Primary family | Also feeds |
|------------|----------------|------------|
| customerID | — (excluded) | — |
| gender | household | — |
| SeniorCitizen | household | risk |
| Partner | household | engagement |
| Dependents | household | engagement |
| tenure | tenure | risk, engagement |
| PhoneService | connectivity | engagement |
| MultipleLines | connectivity | — |
| InternetService | connectivity | addon, risk |
| OnlineSecurity | addon | risk |
| OnlineBackup | addon | — |
| DeviceProtection | addon | — |
| TechSupport | addon | — |
| StreamingTV | addon | — |
| StreamingMovies | addon | — |
| Contract | contract | risk, engagement |
| PaperlessBilling | payment | risk |
| PaymentMethod | payment | risk |
| MonthlyCharges | billing | risk |
| TotalCharges | billing | — |
| Churn | — (target) | — |

---

*For research and educational use only. Not business or financial advice. Churn predictions are experimental until validated on holdout data.*
