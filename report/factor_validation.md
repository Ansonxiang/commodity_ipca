# Factor Implementation Validation Report

**Date**: 2025-07-17
**Scope**: All 16 factor scripts in `factor/` and their parquet outputs in `output/factors/`

---

## Summary

| Factor | Logic | Data | Verdict | Notes |
|--------|-------|------|---------|-------|
| MOM3 | ✅ | ✅ | **PASS** | |
| MOM12 | ✅ | ✅ | **PASS** | Skip-t-1 verified numerically |
| CTR18 | ✅ | ✅ | **PASS** | |
| CTR36 | ✅ | ✅ | **PASS** | |
| R52WH | ✅ | ✅ | **PASS** | Range correctly in (0, 1] |
| IVOL | ✅ | ✅ | **PASS** | Uses regression residuals, not raw std |
| SKEWNESS | ✅ | ⚠️ | **PASS** | 24 rows hit theoretical skewness bound (±15.87) |
| MAX | ✅ | ⚠️ | **PASS** | 7 rows negative (all-down months); expected |
| ES | ✅ | ✅ | **PASS** | All values ≤ 0, correct sign |
| BASIS | ✅ | ⚠️ | **PASS w/ WARNING** | 1 extreme outlier (FB 2019-11 = 15.06) from data error |
| BASM3 | ✅ | ⚠️ | **PASS w/ WARNING** | Inherits BASIS outlier; kurtosis = 4429 |
| BASM12 | ✅ | ⚠️ | **PASS w/ WARNING** | Inherits BASIS outlier; kurtosis = 4258 |
| BETACMKT | ✅ | ✅ | **PASS** | Mean ≈ 1.0 as expected |
| VOLM | ⚠️ | ✅ | **PASS w/ NOTE** | min_periods=6 instead of 12 |
| OPNI | ✅ | ❌ | **FAIL** | Extreme outliers from continuous contract OI rollovers |
| ALIQ | ✅ | ✅ | **PASS** | |

**Result: 13 PASS, 3 PASS w/ WARNING, 1 FAIL (OPNI data quality)**

---

## Detailed Findings

### 1. MOM3 — **PASS** ✅

**Definition**: Cumulative return from month t-3 to t-1.

**Logic check**: Rolling 3-month product of `(1+ret)`, then `shift(1)`. At row t, the shift ensures the window covers months t-3, t-2, t-1. ✅

**Statistics**:
- Shape: 10,802 rows × 90 symbols × 312 months
- Mean: 0.0097, Std: 0.135, Range: [-0.76, 1.71]
- NaN ratio: 0%
- Cross-sectional std mean: 0.108

**Verdict**: Correct implementation, reasonable distribution.

---

### 2. MOM12 — **PASS** ✅

**Definition**: Cumulative return from month t-12 to t-2 (skip month t-1).

**Logic check**: Rolling 11-month product of `(1+ret)`, then `shift(2)`. The `shift(2)` is key — it ensures month t-1 is excluded. ✅

**Numerical verification**: For symbol A at month 2001-04:
- Manual computation (t-12 to t-2): -0.134016
- Computed value: -0.134016
- **Match confirmed** ✅

**Statistics**:
- Shape: 10,043 rows × 81 symbols × 303 months
- Mean: 0.033, Std: 0.267, Range: [-0.72, 3.52]
- NaN ratio: 0%

**Verdict**: Correctly skips month t-1. Verified numerically.

---

### 3. CTR18 — **PASS** ✅

**Definition**: Cumulative return from month t-18 to t-1.

**Logic check**: Rolling 18-month product, `shift(1)`. Same pattern as MOM3 but longer window. ✅

**Statistics**:
- Shape: 9,564 rows × 78 symbols × 297 months
- Mean: 0.057, Std: 0.348

---

### 4. CTR36 — **PASS** ✅

**Definition**: Cumulative return from month t-36 to t-1.

**Logic check**: Rolling 36-month product, `shift(1)`. ✅

**Statistics**:
- Shape: 8,211 rows × 70 symbols × 279 months
- Mean: 0.122, Std: 0.476
- Fewer rows (8,211 vs 10,802 for MOM3) due to longer history requirement. ✅

---

### 5. R52WH — **PASS** ✅

**Definition**: Current price / 52-week (252 trading day) high price.

**Logic check**: `daily["settle"] / rolling(252).max()`, take end-of-month value. ✅

**Statistics**:
- Shape: 10,335 rows × 82 symbols × 306 months
- Range: [0.217, 1.000] — correctly bounded in (0, 1]
- Mean: 0.847, negatively skewed (-1.14) — most values near 1.0 as expected

**Verdict**: Correct. All values in valid range.

---

### 6. IVOL — **PASS** ✅

**Definition**: Std of residuals from regressing daily excess returns on EW commodity market return, rolling 12 months, min 120 obs.

**Logic check**:
- Computes equal-weighted market return per date ✅
- Uses `np.linalg.lstsq` with intercept (constant + market return) ✅
- Takes `resid.std(ddof=1)` ✅
- Requires ≥120 observations ✅

**Statistics**:
- Shape: 10,674 rows × 85 symbols × 310 months
- Mean: 0.0141, Std: 0.0064 — reasonable for daily return residual std
- All positive ✅

**Verdict**: Correctly uses regression residuals (not raw return std).

---

### 7. SKEWNESS — **PASS** ✅ (minor data note)

**Definition**: Skewness of daily returns over past 12 months.

**Logic check**: `rolling(252, min_periods=120).skew()`, end-of-month value. ✅

**Statistics**:
- Shape: 10,674 rows × 85 symbols × 310 months
- Range: [-15.87, 15.87] — these are the theoretical bounds for n=252 sample skewness
- 24 rows hit |skewness| > 10, suggesting near-degenerate return windows (all same except one outlier)

**Verdict**: Code correct. Extreme values are a data quality issue, not a logic bug.

---

### 8. MAX — **PASS** ✅

**Definition**: Maximum daily return within the past month.

**Logic check**: `groupby(["year_month", "symbol"])["ret"].max()`. ✅

**Statistics**:
- Shape: 11,211 rows × 90 symbols × 316 months
- Mean: 0.030, Range: [-0.025, 0.200]
- 7 rows (0.06%) have negative values — these are months where ALL daily returns were negative
- Max value = 0.200 matches the 20% daily return filter in `get_daily_returns()`

**Verdict**: Correct. Negative MAX values are expected for months with only negative returns.

---

### 9. ES — **PASS** ✅

**Definition**: Mean of worst (lowest) 5% of daily returns over past 12 months.

**Logic check**:
- Sorts returns ascending: `np.sort(ret_arr[start:end+1])` ✅
- Takes first `n5 = max(1, int(n * 0.05))` elements (the lowest) ✅
- Computes `mean()` of these worst returns ✅

**Statistics**:
- Shape: 10,674 rows × 85 symbols × 310 months
- **All values ≤ 0** ✅ (ES measures the mean of worst losses)
- Mean: -0.037, Range: [-0.132, 0.000]

**Verdict**: Correctly computes expected shortfall with proper sign convention.

---

### 10. BASIS — **PASS w/ WARNING** ⚠️

**Definition**: Second nearby price / First nearby price - 1.

**Logic check**: `settle1 / settle0 - 1` using `get_continuous_quotes(nearby=0)` and `nearby=1`. ✅

**Data issue**: 1 extreme outlier found:
- **FB (fiberboard) 2019-11-29**: Second nearby settle jumped from 91.1 to **1550.0** on the last trading day of the month
- This produces BASIS = 1550/96.5 - 1 = **15.06**
- Root cause: Data error in the second nearby continuous contract for FB

**Statistics**:
- Shape: 10,900 rows × 86 symbols × 316 months
- Mean: 0.003, Median: 0.002 (reasonable for term structure slope)
- Skewness: 89.9, Kurtosis: 8929 — entirely driven by the single outlier

**Recommendation**: Add outlier filtering (e.g., winsorize or clip |BASIS| > 0.5).

---

### 11. BASM3 — **PASS w/ WARNING** ⚠️

**Definition**: BASIS(t) - BASIS(t-3).

**Logic check**: Computes BASIS first, then takes the 3-month change via `shift(3)`. ✅

**Data issue**: Inherits the BASIS outlier. Kurtosis = 4429.

**Recommendation**: Fix upstream in BASIS first.

---

### 12. BASM12 — **PASS w/ WARNING** ⚠️

**Definition**: BASIS(t) - BASIS(t-12).

**Logic check**: Same structure as BASM3 with 12-month lag. ✅

**Data issue**: Same as BASM3. Kurtosis = 4258.

---

### 13. BETACMKT — **PASS** ✅

**Definition**: Beta from regressing daily excess returns on EW commodity market return, rolling 12 months.

**Logic check**: Same regression setup as IVOL, but extracts `beta[1]` (slope coefficient) instead of residual std. ✅

**Statistics**:
- Shape: 10,674 rows × 85 symbols × 310 months
- **Mean: 1.003** — close to 1.0 as expected (EW market return is the average, so average beta ≈ 1.0) ✅
- Range: [-0.63, 5.82]
- 96.4% positive

**Verdict**: Correct. Mean ≈ 1.0 confirms proper construction.

---

### 14. VOLM — **PASS w/ NOTE** ⚠️

**Definition**: log(avg volume past 1 month / avg volume past 12 months).

**Logic check**:
- Computes monthly average volume ✅
- 12-month rolling average uses **min_periods=6** (not 12) — minor deviation
- Takes log of ratio ✅

**Note on min_periods**: The code uses `min_periods=6` for the 12-month rolling average, meaning VOLM can be computed with only 6 months of volume history. This is a relaxation that allows more data points but slightly deviates from the strict definition. Only 9 symbols have <12 total months, so the practical impact is minimal.

**Statistics**:
- Shape: 9,817 rows × 90 symbols × 311 months
- Mean: -1.47 — indicates recent volume tends to be below 12-month average (common pattern)
- 94 rows (0.96%) with VOLM < -8 (very low recent volume vs history)

---

### 15. OPNI — **FAIL** ❌

**Definition**: (OI_t - OI_{t-1}) / OI_{t-1} where OI is month-end open interest.

**Logic check**: The code correctly computes end-of-month OI, takes percentage change. ✅

**CRITICAL DATA ISSUE**: The factor uses open interest from continuous contract (XX00) data, which tracks different underlying contracts over time. When the continuous series rolls to a new contract, OI can jump by orders of magnitude.

**Evidence** (symbol Y, soybean oil):
```
2017-01 end-of-month OI:        2
2017-02 end-of-month OI:        2
2017-03 end-of-month OI:  316,256
→ OPNI = (316256 - 2) / 2 = 158,127
```

**Impact**:
- 12.55% of rows (1,161/9,251) have |OPNI| > 10
- 5.4% of rows (499/9,251) have |OPNI| > 100
- Max value: 158,127 (meaningless as a characteristic)

**Root cause**: Continuous contract OI reflects the OI of whichever specific delivery month is tracked. Near expiry, OI drops to near-zero; after rollover, OI jumps to the new contract's (large) OI. These jumps are artifacts of the continuous contract construction, not real open interest changes.

**Recommendation**: Use main contract OI (FSTYPE=1) or aggregate symbol-level OI instead of continuous contract OI. Alternatively, use `get_main_contract_quotes()` which returns the dominant contract's OI.

---

### 16. ALIQ — **PASS** ✅

**Definition**: Mean of |daily_return| / daily_volume over past 12 months (Amihud illiquidity).

**Logic check**:
- Filters volume > 0 ✅
- Computes `|ret| / volume` ✅
- Rolling 252-day mean, min 120 obs ✅
- End-of-month value ✅

**Statistics**:
- Shape: 9,529 rows × 84 symbols × 310 months
- All positive ✅
- Mean: 0.00095, right-skewed (skewness = 2.43) — expected for illiquidity measure

---

## Cross-Factor Consistency Checks

### Date Range Coverage
| Factor | Start | End | Months |
|--------|-------|-----|--------|
| MAX | 2000-01 | 2026-04 | 316 |
| MOM3 | 2000-04 | 2026-03 | 312 |
| IVOL/SKEW/ES/BETA | 2000-07 | 2026-04 | 310 |
| MOM12 | 2001-01 | 2026-03 | 303 |
| CTR18 | 2001-07 | 2026-03 | 297 |
| CTR36 | 2003-01 | 2026-03 | 279 |

Factors requiring longer history naturally have later start dates. ✅

### Symbol Coverage
- Range: 70 (CTR36) to 90 (MOM3, MAX, VOLM) symbols
- Factors with 12-month rolling windows: ~85 symbols
- Average observations per month: 29-36

### Sign Conventions
- **ES**: All ≤ 0 ✅ (measures worst losses)
- **IVOL, ALIQ**: All > 0 ✅ (std dev, illiquidity measures)
- **R52WH**: All in (0, 1] ✅ (price ratio to high)
- **BETACMKT**: Mean ≈ 1.0 ✅
- **MOM/CTR factors**: Centered around 0, symmetric ✅

---

## Action Items

### Must Fix
1. **OPNI**: Switch from continuous contract OI to main contract OI (`dm.get_main_contract_quotes()` or aggregate symbol-level OI) to avoid rollover-induced OI jumps.

### Recommended
2. **BASIS/BASM3/BASM12**: Add outlier filtering to handle data errors in second nearby contract prices. Suggested: clip |BASIS| at a reasonable threshold (e.g., 0.5) or winsorize at 1%/99%.

### Minor / Optional
3. **VOLM**: Consider changing `min_periods=6` to `min_periods=12` for stricter adherence to the definition.
