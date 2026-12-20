# Code Repository — Storage-Aware Tail Risk Measurement for Natural Gas

## Structure

**Data files** (in `data/`):
- `fred_dhhngsp.csv` — FRED DHHNGSP daily Henry Hub spot prices
- `eia_nymex_futures.csv` — EIA front-month NYMEX futures
- `eia_storage_lower48.csv` — EIA weekly Lower-48 working gas storage

**Core model implementations**:
- `gjr_garch_storage.py` — Gaussian asymmetric storage GJR-GARCH (Table 2)
- `student_t_asym_storage_gjr.py` — Student-t asymmetric storage GJR-GARCH (Tables 3-5)
- `evt_gpd_es.py` — POT-GPD EVT tail fitting, VaR/ES computation
- `benchmarks.py` — Normal-GARCH, Student-t GJR, Plain GARCH-EVT, HS-250
- `backtests.py` — Kupiec, Christoffersen, McNeil-Frey, Acerbi-Szekely tests

**Experimental models**:
- `asym_storage_gjr.py` — Gaussian version (used for Table 2)
- `run_full_horse_race.py` — Rolling backtest script that produces Tables 3-5

## Reproducing the results

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the processed feature file

The processed feature file `features_daily.csv` with log returns, Fourier seasonality,
and storage z-scores needs to be built from the raw data. This file should be in
`data/processed/features_daily.csv` relative to the main workspace.

If starting fresh, you need to:
1. Run `fetch_data.py` to pull raw data (if not already present)
2. Build the feature engineering pipeline that creates:
   - Log returns from spliced spot+futures series
   - Fourier terms d_t with K=2 harmonics (252-day year)
   - Storage z-score S_{t-1} with 3-year same-week burn-in

### 3. Run the horse race

```bash
python run_full_horse_race.py
```

This produces:
- `horse_race_backtest_q990.csv` (Table 3, q=0.99)
- `horse_race_backtest_q995.csv` (Table 3, q=0.995)
- `horse_race_dm_q990.csv` (Table 5, q=0.99)
- `horse_race_dm_q995.csv` (Table 5, q=0.995)
- `stress_uri_2021.png` (Figure 1)
- `horse_race_es_comparison.png` (Figure 2)

### 4. Reproduce Table 2 parameter estimates

```python
from asym_storage_gjr import AsymStorageGJRGARCH
import pandas as pd
import numpy as np

df = pd.read_csv('../data/processed/features_daily.csv', parse_dates=['date'])
df = df.dropna(subset=['log_return','r_lag','d_t','s_lag']).sort_values('date').reset_index(drop=True)

cut = int(np.floor(0.70 * len(df)))
train = df.iloc[:cut]

model = AsymStorageGJRGARCH()
fit = model.fit(r=train.log_return.values, d_t=train.d_t.values,
                r_lag=train.r_lag.values, s_lag=train.s_lag.values)

print("Parameters:", fit.params)
print("Robust SE:", fit.se_robust)
print("p-values:", fit.p_values)
```

## Rolling estimation protocol

- Window size: W = 1,260 days (~5 years)
- Refit interval: τ = 252 days (~1 year)
- Rolling test period: 5,226 observations (2002-07-31 to 2026-12-08)
- GPD threshold: 90th percentile of standardized losses
- Confidence levels: q ∈ {0.99, 0.995}

## Key notes

- Storage z-score S_{t-1} is zero before 2013-01-01 (EIA data starts 2010, 3-year burn-in needed)
- Pre-1997 futures are scaled by 1.146 (spot/futures ratio on 1997-01-07)
- All results use Bollerslev-Wooldridge robust standard errors
- Student-t innovations use constrained nu ∈ [2.1, 30]
- GPD shape parameter xi is constrained to [-0.95, 0.99]

## File manifest

```
code_repository/
├── README.md
├── requirements.txt
├── data/
│   ├── fred_dhhngsp.csv
│   ├── eia_nymex_futures.csv
│   └── eia_storage_lower48.csv
├── asym_storage_gjr.py          # Gaussian model (Table 2)
├── student_t_asym_storage_gjr.py # Student-t model (Tables 3-5)
├── gjr_garch_storage.py          # Shared variance filter
├── evt_gpd_es.py                 # POT-GPD tail model
├── benchmarks.py                 # Competing models
├── backtests.py                  # Coverage/ES tests
├── diebold_mariano.py            # DM test implementation
├── run_full_horse_race.py        # Main script → Tables 3-5, Figures 1-2
└── run_subsample_deficit.py      # Subsample DM test (Table 5 bottom)
```

## Citation

If you use this code, please cite:

Patil, A. K. (2026). Storage-Aware Tail Risk Measurement for Natural Gas: A GJR-GARCH-EVT Approach with Asymmetric Conditioning. QRD 2027 — IITB-Citadel Securities Quantitative Research Lab.
