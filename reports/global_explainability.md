# Global Explainability — V1

**Version:** `explainability-v1.0.0`

Coefficients describe **model association** on scaled inputs, not causal churn effects.

## Top churn-increasing associations

- `risk_new_customer_month_to_month` — coef 0.5224, OR 1.686
- `internet_service_Fiber optic` — coef 0.3395, OR 1.404
- `is_fiber_customer` — coef 0.3395, OR 1.404
- `monthly_charge_to_total_charge_ratio` — coef 0.3330, OR 1.395
- `streaming_movies_enabled` — coef 0.2712, OR 1.311
- `streaming_tv_enabled` — coef 0.2536, OR 1.289
- `monthly_charge_percentile` — coef 0.2342, OR 1.264
- `tenure_bucket` — coef 0.2255, OR 1.253
- `has_internet_service` — coef 0.2201, OR 1.246
- `has_no_addons` — coef 0.1824, OR 1.200

## Top churn-decreasing associations

- `monthly_charges` — coef -0.8375, OR 0.433
- `tenure` — coef -0.4684, OR 0.626
- `tenure_charge_interaction` — coef -0.4228, OR 0.655
- `is_new_customer` — coef -0.2540, OR 0.776
- `fiber_without_security_or_support` — coef -0.2340, OR 0.791
- `internet_service_No` — coef -0.2201, OR 0.802
- `internet_service_DSL` — coef -0.1632, OR 0.849
- `contract_commitment_score` — coef -0.1555, OR 0.856
- `has_many_addons` — coef -0.1505, OR 0.860
- `total_charges_was_missing` — coef -0.1413, OR 0.868

## Feature family |coefficient| share

- billing: 20.30%
- internet_services: 20.11%
- lifecycle: 17.34%
- addons: 13.88%
- other: 10.13%
- contract: 7.98%
- risk_interactions: 5.71%
- payment: 3.53%
- household: 1.02%
