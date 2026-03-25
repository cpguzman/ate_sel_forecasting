# SEL Forecasting – Day-Ahead EV Charging Session Prediction

**Author:** Juan Carlos Cortez

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Data](#data)
4. [Pipeline Description](#pipeline-description)
5. [Prerequisites](#prerequisites)
6. [Installation & Setup](#installation--setup)
7. [How to Run](#how-to-run)
8. [Configuration](#configuration)
9. [Output](#output)
10. [Notes](#notes)

---

## Overview

This project implements a **day-ahead forecasting pipeline** for electric vehicle (EV) charging sessions in shared residential buildings (condominiums). The system predicts, for each user and each day, whether a charging session will occur, when it will start, and the expected duration and energy consumption.

The pipeline is organized in **three phases**:

| Phase | Task | Method |
|-------|------|--------|
| **Phase 1** | Session occurrence (will a session happen tomorrow?) | Binary classification |
| **Phase 2** | Start hour prediction | Regression |
| **Phase 3** | Duration & energy forecasting | Random Forest (default) / KNN |

---

## Repository Structure

```
SEL_forecasting/
│
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
│
├── 01_SEL_session_daily.py          # Phase 1 – Daily session occurrence prediction
├── 02_SEL_start_hour.py             # Phase 2 – Start hour regression
├── 03_SEL_EV_forecasting.py         # Phase 3 – Duration & energy forecasting (main pipeline)
│
├── SEL_forecasting.py               # Combined/legacy forecasting script
├── SEL_forecasting_12.py            # Variant: Phases 1 & 2 combined
├── SEL_forecasting_123.py           # Variant: All three phases combined
│
├── SEL_user_sessions.py             # Session data preprocessing & feature engineering
├── SEL_user_session_eval.py         # User evaluability assessment script
│
├── user_evaluable_flags.csv         # Output: which users are evaluable
├── user_stats.csv                   # Output: descriptive statistics per user
│
├── data/
│   └── mobility_dataset/            # Raw session CSV files (not tracked by git)
│       └── condo_{id}_user_{id}_Session.csv
│
├── dayahead_figures/                # Generated plots per condo (not tracked by git)
│   ├── condo_2/
│   ├── condo_3/
│   ├── condo_4/
│   ├── condo_5/
│   ├── condo_24/
│   └── condo_28/
│
├── dayahead_models/                 # Saved trained models per condo (not tracked by git)
│   ├── condo_2/
│   ├── condo_3/
│   ├── condo_4/
│   ├── condo_5/
│   ├── condo_24/
│   └── condo_28/
│
└── dayahead_results/                # Forecasting results, configs & diagnostics
    ├── run_config_condo_{id}.txt    # Run configuration log per condo
    └── condo_{id}/
        └── user_{id}/
            └── computed_but_unused_condo_{id}_user_{id}.txt
```

### Key Files

| File | Description |
|------|-------------|
| `01_SEL_session_daily.py` | Predicts whether a user will have a charging session on a given day |
| `02_SEL_start_hour.py` | Predicts the start hour of the next session |
| `03_SEL_EV_forecasting.py` | Predicts session duration and energy consumption |
| `SEL_forecasting_123.py` | End-to-end pipeline combining all three phases |
| `SEL_user_sessions.py` | Loads raw CSVs, engineers features (lag features, cyclic encodings, rolling stats) |
| `SEL_user_session_eval.py` | Evaluates which users have enough data to be included in the study |

---

## Data

### Input Data

Session data files are expected at:

```
data/mobility_dataset/condo_{condo_id}_user_{user_id}_Session.csv
```

Each CSV must contain at least the following columns:

- `start_time` – Session start timestamp
- `end_time` – Session end timestamp
- Energy consumption columns (in kWh)
- Duration columns (in hours)

> **Note:** The raw data files are **not included** in the repository (listed in `.gitignore`). You must place them manually in the `data/mobility_dataset/` directory.

### Condominiums and Users

The project covers the following condos and their evaluable users:

| Condo ID | User IDs |
|----------|----------|
| 2 | 6, 7, 8, 10, 11, 12, 55, 58, 98, 366, 368, 372, 374, 467 |
| 3 | 14, 16, 17, 18, 50, 61, 95, 358, 445, 578 |
| 4 | 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 71, 82, 83, 93, 453 |
| 5 | 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 91, 102, 304, 305, 546 |
| 24 | 322, 323, 324 |
| 28 | 378, 382, 383, 422, 424 |

### Device Types

Users are categorized by charging device:

- **plug** – Standard plug connection
- **wallbox** – Dedicated wall-mounted charger
- **plug_to_wallbox** – Transitioned from plug to wallbox during the study

---

## Pipeline Description

### Phase 1 – Session Occurrence Classification (`01_SEL_session_daily.py`)

Predicts whether a user will have a charging session on a given day using binary classification.

**Features used:**
`duration_h_last_session`, `end_hour_sin/cos_last_session`, `weekday_sin/cos_today`, `is_weekend_today`, `sessions_7d`, `hours_since_last_session`, `energy_last/current_session_kwh`, `session_ongoing_flag`

### Phase 2 – Start Hour Prediction (`02_SEL_start_hour.py`)

Predicts the start hour of the next session using regression. Uses all Phase 1 features plus additional lag features from previous sessions (up to 3 sessions back).

**Additional features:**
`start_hour_sin/cos_last_session`, `gap_days_last_session`, `gap_per_kwh_last_session`, `duration_h_prev2/prev3_session`, `energy_prev2/prev3_session_kwh`, `start_hour_sin/cos_prev2/prev3_session`

### Phase 3 – Duration & Energy Forecasting (`03_SEL_EV_forecasting.py`)

Predicts session duration and energy using Random Forest (default) or KNN.

**Base features:**
`weekday_sin/cos_today`, `is_weekend_today`, `hours_since_last_session`, `duration_h_last_session`, `energy_last/current_session_kwh`, `gap_days_last_session`, `gap_per_kwh_last_session`

### Evaluation Metrics (KPIs)

| KPI | Description | Tolerance |
|-----|-------------|-----------|
| **SCR** | Session Classification Rate | ±2.0 hours |
| **ELR** | Energy Level Rate | ±1.0 hour |
| **DUR** | Duration accuracy | ±1.0 hour |
| **QEB** | Quantile Energy Bands | q_low=0.1, q_med=0.5, q_high=0.9 |

---

## Prerequisites

- **Python 3.10** (tested with CPython 3.10 on Windows)
- **pip** package manager

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd SEL_forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .envSEL
```

### 3. Activate the virtual environment

**Windows (Command Prompt):**
```bash
.envSEL\Scripts\activate.bat
```

**Windows (PowerShell):**
```bash
.envSEL\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
source .envSEL/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Key dependencies include:
- `numpy`
- `pandas`
- `scikit-learn`
- `scipy`
- `matplotlib`
- `tensorflow` / `keras` (for neural network variants)
- `joblib`
- `h5py`

### 5. Place the data

Copy the session CSV files into:

```
data/mobility_dataset/
```

Files should follow the naming convention:
```
condo_{condo_id}_user_{user_id}_Session.csv
```

---

## How to Run

### Step 0 – Evaluate user eligibility (optional)

Check which users have sufficient data for training and testing:

```bash
python SEL_user_session_eval.py
```

This produces `user_evaluable_flags.csv` with evaluability flags. A user is considered evaluable if they have:
- ≥ 80 sessions **before** the cutoff date (`2025-02-01`)
- ≥ 20 sessions **after** the cutoff date

### Step 1 – Run Phase 1 (Session occurrence)

```bash
python 01_SEL_session_daily.py
```

### Step 2 – Run Phase 2 (Start hour prediction)

```bash
python 02_SEL_start_hour.py
```

### Step 3 – Run Phase 3 (Duration & energy forecasting)

```bash
python 03_SEL_EV_forecasting.py
```

### Alternative – Run all phases at once

```bash
python SEL_forecasting_123.py
```

---

## Configuration

Key parameters are defined at the top of each script. The main settings are:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CONDO_ID` | varies | Target condominium ID |
| `USER_IDS` | varies | List of user IDs to process |
| `CUTOFF_DATE` | `2025-02-01` | Train/test split date |
| `LOOKBACK_DAYS` | `7` | Number of days for rolling features |
| `START_TIME_MODE` | `regression` | Start time prediction method |
| `PHASE3_METHOD` | `rf` | Phase 3 model (`rf` = Random Forest, `knn` = K-Nearest Neighbors) |
| `PHASE3_KNN_K` | `5` | Number of neighbors for KNN (if used) |
| `SCR_TOL_HOURS` | `2.0` | Tolerance for session classification |
| `ELR_TOL_HOURS` | `1.0` | Tolerance for energy level |
| `DUR_TOL_HOURS` | `1.0` | Tolerance for duration |

See any `dayahead_results/run_config_condo_{id}.txt` for a complete example of a run configuration.

---

## Output

### Results (`dayahead_results/`)

- **`run_config_condo_{id}.txt`** – Full configuration log for each run
- **`condo_{id}/user_{id}/`** – Per-user results including predictions and diagnostics
- **`computed_but_unused_*.txt`** – Lists of engineered features that were computed but not used in the final models (for reference: `avg_duration_30d`, `avg_energy_30d`, `day`, `first_end_time`, `first_start_time`, `sessions_30d`)

### Figures (`dayahead_figures/`)

Generated plots organized by condo, including prediction vs. actual comparisons.

### Models (`dayahead_models/`)

Serialized trained models organized by condo, for reuse or inspection.

### Summary Files

- **`user_stats.csv`** – Descriptive statistics per user (session counts, durations, energy, active days, evaluability)
- **`user_evaluable_flags.csv`** – Binary evaluability flags per user

---

## Notes

- The `end_time_is_departure` flag in `user_stats.csv` indicates whether the session end time corresponds to the actual vehicle departure (relevant for wallbox users where `True`) or not (plug users where `False`).
- Users with `read_or_validation_error` in the stats file have data quality issues (e.g., non-datetime columns) and are excluded from the analysis.
- Users marked as `insufficient_activity_after_cutoff` do not have enough post-cutoff sessions (< 20 sessions or < 10 active days) for reliable test evaluation.
- The `SEL_forecasting.py`, `SEL_forecasting_12.py` files are earlier/variant versions of the pipeline. The canonical pipeline uses the numbered scripts (`01_`, `02_`, `03_`).