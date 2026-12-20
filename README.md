# Storage-Aware Tail Risk Measurement for Natural Gas
### A GJR-GARCH-EVT Approach with Asymmetric Conditioning

**QRD 2027 — IITB-Citadel Securities Quantitative Research Lab, IIT Bombay**
Submission: December 2026

---

## Overview

This repository contains all code, data, and results for the paper
*"Storage-Aware Tail Risk Measurement for Natural Gas: A GJR-GARCH-EVT
Approach with Asymmetric Conditioning"*.

The core contribution is **t-Asym-Storage-EVT**, a conditional tail-risk model
that embeds weekly EIA storage z-scores asymmetrically into a Student-t
GJR-GARCH variance equation, combined with a Peaks-Over-Threshold Generalised
Pareto Distribution tail model.

Key findings:
- Storage conditioning is statistically significant in the 2013–2026 storage-active sample (θ_p, p = 0.006 under Student-t; Gaussian LR = 6.91, p = 0.009)
- Rolling re-estimation (5-year window, annual refit) is necessary for proper VaR/ES coverage
- **t-Asym-Storage-EVT** is the only EVT model passing Kupiec, Christoffersen, McNeil–Frey, and Acerbi–Szekely Z2 tests at both q = 0.99 and q = 0.995
- Statistically dominates HS-250, Storage-GJR-EVT, and Normal-GARCH (q = 0.995) under the strictly consistent Patton–Ziegel–Chen (2019) / Fissler–Ziegel scoring rule

---

## Repository Structure

```
.
├── data/
│   ├── fetch_data.py           # Download raw data from FRED and EIA (no API key needed)
│   ├── build_features.py       # Build daily spliced series and Thursday-aligned storage z-scores
│   ├── raw/                    # Raw CSVs (included for reproducibility)
│   └── processed/              # features_daily.csv (8,158 rows, 1994–2026)
│
├── src/
│   ├── gjr_garch_storage.py    # StorageGJRGARCH model (Gaussian, symmetric)
│   ├── evt_gpd_es.py           # POT-GPD fitting, VaR/ES, leverage bounds
│   ├── benchmarks.py           # Normal-GARCH, Student-t GJR, HS-250, Plain GARCH-EVT
│   └── backtests.py            # Kupiec, Christoffersen, McNeil-Frey, Acerbi-Szekely tests
│
├── experiments/
│   ├── run_main_comparison.py  # Fixed-window 5-model backtest
│   └── run_stress_episodes.py  # Amaranth 2006, 2008 crisis, Winter Storm Uri figures
│
├── experimental_models/        # Model extensions and final horse race
│   ├── student_t_asym_storage_gjr.py  # FINAL MODEL: t-Asym-Storage-EVT
│   ├── asym_storage_gjr.py            # Gaussian asymmetric storage model
│   ├── seasonal_gjr.py                # Seasonal volatility multiplier
│   ├── diebold_mariano.py             # Fissler-Ziegel DM test
│   ├── run_rolling_comparison.py      # Rolling backtest (5 models)
│   └── run_full_horse_race.py         # 6-model horse race + DM tests (MAIN RESULTS)
│
├── results/                    # All output figures and CSV tables
├── notebooks/
│   └── threshold_and_diagnostics.ipynb  # Mean Excess plot, GPD diagnostics
├── paper/
│   ├── main.tex                # Full paper LaTeX source
│   └── references.bib          # Bibliography
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Fetch raw data (optional — raw CSVs already included)

```bash
python data/fetch_data.py
```

### 3. Build features

```bash
python data/build_features.py
```

### 4. Run the main horse race (rolling estimation, all 6 models)

```bash
python experimental_models/run_full_horse_race.py
```

This produces the main backtest tables and Fissler–Ziegel scoring results
in `experimental_models/results/`.

### 5. Run stress episode analysis

```bash
python experiments/run_stress_episodes.py
```

Produces four-panel figures for Amaranth 2006, 2008 Crisis, and Winter Storm Uri.

### 6. Open the diagnostics notebook

```bash
jupyter notebook notebooks/threshold_and_diagnostics.ipynb
```

---

## Data Sources

| Dataset | Source | Coverage |
|---|---|---|
| Henry Hub spot price | [FRED DHHNGSP](https://fred.stlouisfed.org/series/DHHNGSP) | 1997–2026 |
| NYMEX front-month futures | [EIA rngc1d](https://www.eia.gov/dnav/ng/hist/rngc1d.htm) | 1994–2024 |
| Lower-48 working gas storage | [EIA nw2_epg0_swo_r48_bcfw](https://www.eia.gov/dnav/ng/hist/nw2_epg0_swo_r48_bcfw.htm) | 2010–2026 |

No API keys required. All data is fetched from public EIA and FRED endpoints.

---

## Key Results

### Coverage tests (rolling, q = 0.99, n = 6,898)

| Model | Exc. Rate | Kupiec p | CC p | MF p | Z2 p |
|---|---|---|---|---|---|
| HS-250 | 1.49% | 0.000 ❌ | 0.000 ❌ | 0.064 ✓ | 0.002 ❌ |
| Normal-GARCH | 1.29% | 0.020 ❌ | 0.021 ❌ | 0.000 ❌ | 0.003 ❌ |
| Student-t GJR | 0.90% | 0.390 ✓ | 0.394 ✓ | 0.865 ✓ | 0.252 ✓ |
| Plain GARCH-EVT | 1.23% | 0.061 ✓ | 0.060 ✓ | 0.206 ✓ | 0.063 ✓ |
| Storage-GJR-EVT | 1.15% | 0.236 ✓ | 0.198 ✓ | 0.040 ❌ | 0.155 ✓ |
| **t-Asym-Storage-EVT** | **1.13%** | **0.285 ✓** | **0.231 ✓** | **0.141 ✓** | **0.209 ✓** |

### Diebold–Mariano (Patton–Ziegel–Chen / Fissler–Ziegel score)

| Benchmark | q = 0.99 DM (p) | q = 0.995 DM (p) |
|---|---|---|
| vs HS-250 | +4.18 (<0.001) | +3.85 (<0.001) |
| vs Normal-GARCH | +1.41 (0.080) | +1.86 (0.031) |
| vs Storage-GJR-EVT | +2.16 (0.015) | +1.96 (0.025) |

---

## Requirements

- Python 3.9+
- See `requirements.txt` for full package list
- Key packages: `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`

---

## Citation

If you use this code or results, please cite:

```
Patil, Atharv Kamlesh. Storage-Aware Tail Risk Measurement for Natural Gas:
A GJR-GARCH-EVT Approach with Asymmetric Conditioning.
Department of Information Technology, Dwarkadas J. Sanghvi College of Engineering.
QRD 2027, December 2026.
```
