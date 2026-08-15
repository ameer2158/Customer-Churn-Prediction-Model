# Feature Redundancy Audit (V1 → V1.1)

**V1 model features:** 78

## addon_adoption_ratio

- Observed range: [0.0, 6.0]
- **Bug:** V1 divides addon_count by has_internet_service (0/1), not by 6 addon slots.
- **V1.1 fix:** `addon_count / 6` clipped to [0, 1]

## Exact duplicate pairs

- `total_charges` ↔ `historical_revenue_proxy`
- `partner_Yes` ↔ `has_partner`
- `dependents_Yes` ↔ `has_dependents`
- `phone_service_No` ↔ `multiple_lines_No phone service`
- `internet_service_Fiber optic` ↔ `is_fiber_customer`
- `contract_Month-to-month` ↔ `is_month_to_month`
- `contract_One year` ↔ `is_one_year_contract`
- `contract_Two year` ↔ `is_two_year_contract`
- `contract_Two year` ↔ `is_long_term_contract`
- `payment_method_Electronic check` ↔ `is_electronic_check`
- `is_two_year_contract` ↔ `is_long_term_contract`
- `high_charge_new_customer` ↔ `risk_new_customer_high_charge`
- `addon_count` ↔ `addon_adoption_ratio`

## Planned V1.1 removals

- **historical_revenue_proxy** → keep `total_charges` (exact_duplicate)
- **has_partner** → keep `partner_Yes` (exact_duplicate)
- **has_dependents** → keep `dependents_Yes` (exact_duplicate)
- **is_fiber_customer** → keep `internet_service_Fiber optic` (exact_duplicate)
- **is_month_to_month** → keep `contract_Month-to-month` (exact_duplicate)
- **is_one_year_contract** → keep `contract_One year` (exact_duplicate)
- **is_two_year_contract** → keep `contract_Two year` (exact_duplicate)
- **is_long_term_contract** → keep `contract_Two year` (exact_duplicate)
- **is_electronic_check** → keep `payment_method_Electronic check` (exact_duplicate)
- **risk_new_customer_high_charge** → keep `high_charge_new_customer` (exact_duplicate)
- **multiple_lines_No phone service** → keep `phone_service_No` (exact_duplicate)
