# -*- coding: utf-8 -*-
"""
Three-Stage EV Session Forecasting (Day-Ahead) for Condominium Users

Stage 1 (Phase 1): Day-ahead session-day detection (binary) -> P(session today)
Stage 2 (Phase 2): Start time prediction (hour-of-day) conditional model, used operationally
Stage 3 (Phase 3): Energy and duration prediction given (day features + predicted start hour)

Key updates (current version):
1) Phase 3 option at the top: Random Forest vs k-NN (mean) vs k-NN (distance-weighted).
2) Phase 3 k-NN can be distance-weighted to prioritize most similar days.
3) Explicit feature lists at the top per phase, plus visibility of computed-but-unused columns.
4) KPI output updated to keep ONLY the selected KPIs (10 KPI slides):
   - Operational Precision (OP) [Stage 1]
   - Operational Recall (OR) [Stage 1]
   - Early/Late Rate (ELR_early, ELR_late) [Stage 2]
   - Quantile Error Band for Start (QEB q10/q50/q90) [Stage 2]
   - Under/Over Duration Rate (UDR, ODR) [Stage 3]
   - Duration Ratio Bias (DRB) [Stage 3]
   - Session Coverage Rate (SCR) [Stages 1–3]
   - Under/Over-forecast Energy Share (UES, OES) [Stage 3]
   - Energy Ratio Bias (ERB) [Stage 3]
   - Energy Not Served (ENS, ENS_rate) [Stages 1–3]
5) Multi-user support: loop over several users and save per-user outputs + an aggregated KPI table.

Assumptions:
- We forecast only the FIRST session of each day.
- Phase 2 is trained using positive days (days with a session) but is applied operationally
  to any day where Phase 1 predicts a session-day.
- Phase 3 is trained using positive days (days with a session) but is applied operationally
  to any day where Phase 1 predicts a session-day (using Phase 2 predicted start hour).

Expected input CSV columns per user:
  ['id', 'start_time', 'end_time', 'total_energy']
"""

import os
import re
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBClassifier, XGBRegressor
import joblib

# import tensorflow as tf  # only for seeding


# =============================================================================
# Global Configuration
# =============================================================================

# -------------------------
# Data location and users
# -------------------------

# ### Configuration 1
# CONDO_ID = 28
# # Option A: manual list
# USER_IDS = [378, 382, 383, 422, 424]

### Configuration 2
CONDO_ID = 3
# Option A: manual list
USER_IDS = [16, 18, 95]


# Option B: auto-discover users by filename (set USER_IDS=None to enable)
AUTO_DISCOVER_USERS = True
# AUTO_DISCOVER_USERS = False

DATA_DIR = os.path.join("data", "mobility_dataset")
CSV_TEMPLATE = "condo_{condo_id}_user_{user_id}_Session.csv"

# Cutoff date to separate train/val and test (by day 00:00)
CUTOFF_DATE = pd.Timestamp("2025-05-01 00:00:00")

# Number of past days used as temporal context for the day-ahead classifier
LOOKBACK_DAYS = 7

# Seed for partial reproducibility
RANDOM_SEED = 42

# Directories for saving outputs
RESULTS_BASE_DIR = "dayahead_results"
MODEL_BASE_DIR = "dayahead_models"
FIGURES_BASE_DIR = "dayahead_figures"

# -------------------------
# Phase 2 start time mode
# -------------------------
# "regression" (circular sin/cos) or "classification" (hour bins)
START_TIME_MODE = "regression"

# If classification: hour bins for start time (edges in hours [0,24])
START_TIME_BINS = [0, 3, 6, 9, 12, 15, 18, 21, 24]

# -------------------------
# Phase 3 method selection
# -------------------------
# Options:
#   - "knn_mean": k-NN with simple mean of neighbors
#   - "knn_distance": k-NN with inverse-distance weighting (recommended)
#   - "rf": Random Forest regressors (energy and duration)
PHASE3_METHOD = "rf"

PHASE3_KNN_K = 5
PHASE3_KNN_EPS = 1e-6
PHASE3_KNN_POWER = 1.0  # weight = 1/(d+eps)^power

# Random Forest settings (Phase 3)
PHASE3_RF_N_ESTIMATORS = 300
PHASE3_RF_MAX_DEPTH = None
PHASE3_RF_MIN_SAMPLES_LEAF = 2

# Plot examples (Phase 3)
PHASE3_NUM_EXAMPLES = 5

# -------------------------
# KPI settings (selected KPI set)
# -------------------------
# SCR tolerance for start-time alignment (hours)
SCR_TOL_HOURS = 2.0

# ELR tolerance for labeling "materially early/late" (hours)
ELR_TOL_HOURS = 1.0

# Duration tolerance for ODR/UDR (hours)
DUR_TOL_HOURS = 1.0

# QEB quantiles for start-time signed error
QEB_Q_LOW = 0.10
QEB_Q_MED = 0.50
QEB_Q_HIGH = 0.90

# Small constant to avoid divide-by-zero in ratio metrics
RATIO_EPS = 1e-6


# =============================================================================
# Feature definitions (EXPLICIT LISTS AS REQUESTED)
# =============================================================================

# --- Phase 1 features (daily at 00:00, then sequenced with LOOKBACK_DAYS) ---
PHASE1_FEATURE_COLUMNS = [
    "duration_h_last_session",
    "end_hour_sin_last_session",
    "end_hour_cos_last_session",
    "weekday_sin_today",
    "weekday_cos_today",
    "is_weekend_today",
    "sessions_7d",
    "hours_since_last_session",
    "energy_last_session_kwh",
    "energy_current_session_kwh",
    "session_ongoing_flag",
]

# --- Phase 2 extra features (computed in build_daily_dataset) ---
PHASE2_EXTRA_FEATURE_COLUMNS = [
    "start_hour_sin_last_session",
    "start_hour_cos_last_session",
    "gap_days_last_session",
    "gap_per_kwh_last_session",

    # These three are computed but you can enable/disable them by moving from
    # "computed but unused" to "used".
    # "sessions_30d",
    # "avg_energy_30d",
    # "avg_duration_30d",

    "duration_h_prev2_session",
    "energy_prev2_session_kwh",
    "start_hour_sin_prev2_session",
    "start_hour_cos_prev2_session",
    "duration_h_prev3_session",
    "energy_prev3_session_kwh",
    "start_hour_sin_prev3_session",
    "start_hour_cos_prev3_session",
]

PHASE2_FEATURE_COLUMNS = list(PHASE1_FEATURE_COLUMNS) + PHASE2_EXTRA_FEATURE_COLUMNS

# --- Phase 3 base features + (predicted start hour + sin/cos) ---
PHASE3_BASE_FEATURE_COLUMNS = [
    "weekday_sin_today",
    "weekday_cos_today",
    "is_weekend_today",
    # "sessions_7d",
    # "sessions_30d",
    # "avg_energy_30d",
    # "avg_duration_30d",
    "hours_since_last_session",
    "duration_h_last_session",
    "energy_last_session_kwh",
    "energy_current_session_kwh",
    "gap_days_last_session",
    "gap_per_kwh_last_session",
]
# Phase 3 final feature vector = [start_hour, sin(start), cos(start)] + base features


# =============================================================================
# Utility functions
# =============================================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set seeds for numpy, random, TensorFlow."""
    np.random.seed(seed)
    random.seed(seed)
    # tf.random.set_seed(seed)  # Add this for Neural Networks models


def ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    if not os.path.exists(path):
        os.makedirs(path)


def discover_user_ids(condo_id: int, data_dir: str) -> list[int]:
    """
    Discover user IDs from filenames in data_dir matching:
      condo_{condo_id}_user_{user_id}_Session.csv
    """
    if not os.path.isdir(data_dir):
        return []
    pat = re.compile(rf"^condo_{condo_id}_user_(\d+)_Session\.csv$")
    out = []
    for fn in os.listdir(data_dir):
        m = pat.match(fn)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def load_sessions(condo_id: int, user_id: int, data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Load sessions CSV for a single user and sort by start_time.

    Expected columns: ['id', 'start_time', 'end_time', 'total_energy'].
    """
    csv_name = CSV_TEMPLATE.format(condo_id=condo_id, user_id=user_id)
    csv_path = os.path.join(data_dir, csv_name)
    df = pd.read_csv(csv_path, parse_dates=["start_time", "end_time"])
    df = df.sort_values("start_time").reset_index(drop=True)
    return df


def circular_diff_hours(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Circular absolute difference on a 24h clock: min(|a-b|, 24-|a-b|).
    """
    diff = np.abs(a - b)
    return np.minimum(diff, 24.0 - diff)


def circular_signed_error_hours(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """
    Signed error on a 24h clock mapped to [-12, 12].
    Positive means pred is "later" than true along the shortest direction.

    Implementation:
      e = pred - true
      wrap to [-12, 12] via modulo.
    """
    e = pred - true
    e = (e + 12.0) % 24.0 - 12.0
    return e


def clamp_nonnegative(x: np.ndarray) -> np.ndarray:
    """Clamp negative predictions to zero (operational sanity)."""
    return np.maximum(x, 0.0)


# =============================================================================
# Daily dataset construction
# =============================================================================

def build_daily_dataset(df_sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Build a day-level dataset with features at 00:00 and labels for the first session of the day.

    Labels:
      - y_start_today: 1 if at least one session starts in [D, D+1)
      - first_start_time, first_start_hour
      - first_end_time, first_duration_h, first_energy_kwh
    """
    df = df_sessions.copy()
    if df.empty:
        raise ValueError("No sessions available for this user.")

    df = df.sort_values("start_time").reset_index(drop=True)

    first_day = df["start_time"].min().normalize()
    last_day = df["end_time"].max().normalize()
    day_index = pd.date_range(first_day, last_day, freq="D")

    records = []

    for day in day_index:
        t0 = pd.Timestamp(day)  # 00:00
        t1 = t0 + pd.Timedelta(days=1)

        mask_past = df["end_time"] < t0
        df_past = df[mask_past]

        # Defaults
        start_hour_sin_last = 0.0
        start_hour_cos_last = 0.0

        duration_prev2 = 0.0
        energy_prev2 = 0.0
        start_hour_sin_prev2 = 0.0
        start_hour_cos_prev2 = 0.0

        duration_prev3 = 0.0
        energy_prev3 = 0.0
        start_hour_sin_prev3 = 0.0
        start_hour_cos_prev3 = 0.0

        if not df_past.empty:
            last_sess = df_past.iloc[-1]
            last_start = last_sess["start_time"]
            last_end = last_sess["end_time"]

            duration_h_last = (last_end - last_start).total_seconds() / 3600.0
            end_hour = last_end.hour + last_end.minute / 60.0
            hours_since_last = (t0 - last_end).total_seconds() / 3600.0
            energy_last = float(last_sess["total_energy"])

            start_hour_last = last_start.hour + last_start.minute / 60.0
            angle_start_last = 2.0 * np.pi * (start_hour_last / 24.0)
            start_hour_sin_last = float(np.sin(angle_start_last))
            start_hour_cos_last = float(np.cos(angle_start_last))

            if len(df_past) >= 2:
                prev2 = df_past.iloc[-2]
                p2_start = prev2["start_time"]
                p2_end = prev2["end_time"]
                duration_prev2 = (p2_end - p2_start).total_seconds() / 3600.0
                energy_prev2 = float(prev2["total_energy"])
                start_hour_prev2 = p2_start.hour + p2_start.minute / 60.0
                angle_p2 = 2.0 * np.pi * (start_hour_prev2 / 24.0)
                start_hour_sin_prev2 = float(np.sin(angle_p2))
                start_hour_cos_prev2 = float(np.cos(angle_p2))

            if len(df_past) >= 3:
                prev3 = df_past.iloc[-3]
                p3_start = prev3["start_time"]
                p3_end = prev3["end_time"]
                duration_prev3 = (p3_end - p3_start).total_seconds() / 3600.0
                energy_prev3 = float(prev3["total_energy"])
                start_hour_prev3 = p3_start.hour + p3_start.minute / 60.0
                angle_p3 = 2.0 * np.pi * (start_hour_prev3 / 24.0)
                start_hour_sin_prev3 = float(np.sin(angle_p3))
                start_hour_cos_prev3 = float(np.cos(angle_p3))
        else:
            duration_h_last = 0.0
            end_hour = 0.0
            hours_since_last = 24.0 * 7.0
            energy_last = 0.0

        end_hour_sin = float(np.sin(2.0 * np.pi * end_hour / 24.0))
        end_hour_cos = float(np.cos(2.0 * np.pi * end_hour / 24.0))

        gap_days_last = float(np.clip(hours_since_last / 24.0, 0.0, 365.0))
        denom = max(energy_last, 0.1)
        gap_per_kwh_last = float(np.clip(hours_since_last / denom, 0.0, 500.0))

        weekday = t0.weekday()
        weekday_sin = float(np.sin(2.0 * np.pi * weekday / 7.0))
        weekday_cos = float(np.cos(2.0 * np.pi * weekday / 7.0))
        is_weekend_today = 1.0 if weekday >= 5 else 0.0

        mask_7d = (df["end_time"] >= t0 - pd.Timedelta(days=7)) & (df["end_time"] < t0)
        sessions_7d = float(mask_7d.sum())

        mask_30d = (df["end_time"] >= t0 - pd.Timedelta(days=30)) & (df["end_time"] < t0)
        df_30d = df[mask_30d]
        sessions_30d = float(df_30d.shape[0])
        if df_30d.empty:
            avg_energy_30d = 0.0
            avg_duration_30d = 0.0
        else:
            dur_30 = (df_30d["end_time"] - df_30d["start_time"]).dt.total_seconds() / 3600.0
            avg_duration_30d = float(dur_30.mean())
            avg_energy_30d = float(df_30d["total_energy"].mean())

        mask_ongoing = (df["start_time"] < t0) & (df["end_time"] > t0)
        df_ongoing = df[mask_ongoing]

        if not df_ongoing.empty:
            ongoing = df_ongoing.sort_values("start_time").iloc[-1]
            s_start = ongoing["start_time"]
            s_end = ongoing["end_time"]
            total_energy = float(ongoing["total_energy"])
            total_dur_h = (s_end - s_start).total_seconds() / 3600.0
            elapsed_h = (t0 - s_start).total_seconds() / 3600.0
            if total_dur_h > 0:
                frac = float(np.clip(elapsed_h / total_dur_h, 0.0, 1.0))
                energy_current = total_energy * frac
            else:
                energy_current = 0.0
            session_ongoing_flag = 1.0
        else:
            energy_current = 0.0
            session_ongoing_flag = 0.0

        mask_future_today = (df["start_time"] >= t0) & (df["start_time"] < t1)
        df_today_starts = df[mask_future_today].sort_values("start_time")

        if not df_today_starts.empty:
            y_start_today = 1
            first_session = df_today_starts.iloc[0]
            first_start_time = first_session["start_time"]
            first_start_hour = first_start_time.hour + first_start_time.minute / 60.0

            first_end_time = first_session["end_time"]
            first_duration_h = (first_end_time - first_start_time).total_seconds() / 3600.0
            first_energy_kwh = float(first_session["total_energy"])
        else:
            y_start_today = 0
            first_start_time = pd.NaT
            first_start_hour = np.nan
            first_end_time = pd.NaT
            first_duration_h = 0.0
            first_energy_kwh = 0.0

        records.append({
            "day": t0,

            # Phase 1 core features
            "duration_h_last_session": float(duration_h_last),
            "end_hour_sin_last_session": end_hour_sin,
            "end_hour_cos_last_session": end_hour_cos,
            "weekday_sin_today": weekday_sin,
            "weekday_cos_today": weekday_cos,
            "is_weekend_today": float(is_weekend_today),
            "sessions_7d": sessions_7d,
            "hours_since_last_session": float(hours_since_last),
            "energy_last_session_kwh": float(energy_last),
            "energy_current_session_kwh": float(energy_current),
            "session_ongoing_flag": float(session_ongoing_flag),

            # Labels
            "y_start_today": int(y_start_today),
            "first_start_time": first_start_time,
            "first_start_hour": float(first_start_hour) if pd.notna(first_start_time) else np.nan,
            "first_end_time": first_end_time,
            "first_duration_h": float(first_duration_h),
            "first_energy_kwh": float(first_energy_kwh),

            # Phase 2 extras
            "start_hour_sin_last_session": float(start_hour_sin_last),
            "start_hour_cos_last_session": float(start_hour_cos_last),
            "gap_days_last_session": float(gap_days_last),
            "gap_per_kwh_last_session": float(gap_per_kwh_last),

            # Computed aggregates (available for Phase 3 if enabled)
            "sessions_30d": sessions_30d,
            "avg_energy_30d": avg_energy_30d,
            "avg_duration_30d": avg_duration_30d,

            "duration_h_prev2_session": float(duration_prev2),
            "energy_prev2_session_kwh": float(energy_prev2),
            "start_hour_sin_prev2_session": float(start_hour_sin_prev2),
            "start_hour_cos_prev2_session": float(start_hour_cos_prev2),

            "duration_h_prev3_session": float(duration_prev3),
            "energy_prev3_session_kwh": float(energy_prev3),
            "start_hour_sin_prev3_session": float(start_hour_sin_prev3),
            "start_hour_cos_prev3_session": float(start_hour_cos_prev3),
        })

    return pd.DataFrame.from_records(records)


# =============================================================================
# Phase 1: sequences, split, scaling, XGBoost classifier
# =============================================================================

def build_daily_sequences(X_daily: np.ndarray,
                          y_daily: np.ndarray,
                          day_array: np.ndarray,
                          lookback_days: int):
    """Build overlapping windows: [lookback_days, n_features] -> label of last day."""
    num_days, num_features = X_daily.shape
    if num_days < lookback_days:
        raise ValueError("Not enough days to build sequences with given lookback_days.")

    X_seq_list, y_seq_list, day_seq_list = [], [], []
    for idx in range(lookback_days - 1, num_days):
        X_seq_list.append(X_daily[idx - lookback_days + 1: idx + 1, :])
        y_seq_list.append(y_daily[idx])
        day_seq_list.append(day_array[idx])

    return np.stack(X_seq_list, axis=0), np.array(y_seq_list, dtype=np.int32), np.array(day_seq_list)


def split_train_val_test_sequences(X_seq, y_seq, day_seq, cutoff_date):
    """
    Temporal split:
      - train/val: days < cutoff
      - test:      days >= cutoff
    If train/val is too small or single-class, fallback to 70/15/15 chronological split.
    """
    days = pd.to_datetime(day_seq)

    mask_train_val = days < cutoff_date
    mask_test = days >= cutoff_date

    X_train_val = X_seq[mask_train_val]
    y_train_val = y_seq[mask_train_val]
    days_train_val = days[mask_train_val]

    X_test = X_seq[mask_test]
    y_test = y_seq[mask_test]
    days_test = days[mask_test]

    if len(X_train_val) < 2 or len(np.unique(y_train_val)) < 2:
        print("[Phase 1] Warning: insufficient or single-class train/val before cutoff. "
              "Fallback to 70/15/15 split over all data.")

        order = np.argsort(days)
        X_seq = X_seq[order]
        y_seq = y_seq[order]
        days = days[order]

        n = len(X_seq)
        if n < 3:
            raise ValueError("Not enough samples for fallback split.")

        n_train = max(int(0.7 * n), 1)
        n_val = max(int(0.15 * n), 1)
        if n_train + n_val >= n:
            n_train = n - 2
            n_val = 1

        idx_train = np.arange(0, n_train)
        idx_val = np.arange(n_train, n_train + n_val)
        idx_test = np.arange(n_train + n_val, n)

        return (X_seq[idx_train], y_seq[idx_train]), (X_seq[idx_val], y_seq[idx_val]), (X_seq[idx_test], y_seq[idx_test], days[idx_test])

    order_tv = np.argsort(days_train_val)
    X_train_val = X_train_val[order_tv]
    y_train_val = y_train_val[order_tv]
    n_tv = len(X_train_val)

    n_train = max(int(0.8 * n_tv), 1)
    if n_train >= n_tv:
        n_train = n_tv - 1
    if n_train <= 0:
        raise ValueError("Not enough samples to split train/val.")

    X_train = X_train_val[:n_train]
    y_train = y_train_val[:n_train]
    X_val = X_train_val[n_train:]
    y_val = y_train_val[n_train:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test, days_test)


def scale_feature_sequences(X_train, X_val, X_test):
    """Fit StandardScaler on training features (flatten time) and transform all splits."""
    n_features = X_train.shape[-1]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, n_features))

    def transform(X):
        if X is None or len(X) == 0:
            return X
        X2 = X.reshape(-1, n_features)
        Xs = scaler.transform(X2)
        return Xs.reshape(X.shape)

    return scaler, transform(X_train), transform(X_val), transform(X_test)


def find_best_threshold_bacc(y_true, y_prob, n_steps=19):
    """Select threshold in [0.05, 0.95] maximizing balanced accuracy."""
    thresholds = np.linspace(0.05, 0.95, n_steps)
    best_thr, best_bacc = 0.5, -1.0
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        bacc = balanced_accuracy_score(y_true, y_pred)
        if bacc > best_bacc:
            best_bacc, best_thr = bacc, thr
    return float(best_thr), float(best_bacc)


def evaluate_classifier(y_true, y_prob, threshold):
    """Classification metrics for probabilities + decision threshold (kept for Phase 1 report files)."""
    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    return out


def plot_roc_curve_model(y_true, y_prob, model_name, split_name, output_dir):
    ensure_dir(output_dir)
    if len(np.unique(y_true)) < 2:
        print(f"[INFO] ROC skipped for {model_name} ({split_name}) – single class.")
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = float(roc_auc_score(y_true, y_prob))
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC={auc_val:.3f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC – {model_name} ({split_name})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"roc_{model_name}_{split_name}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_daily_probabilities(dates, y_prob, y_true, threshold, model_name, metrics, split_name, output_dir):
    ensure_dir(output_dir)
    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(dates, y_prob, marker="x", linestyle="None", label="P(start)")
    ax1.axhline(threshold, color="r", linestyle="--", label=f"thr={threshold:.2f}")
    ax1.set_ylabel("Probability")
    ax1.set_ylim(0.0, 1.0)

    ax2 = ax1.twinx()
    ax2.plot(dates, y_true, marker="o", linestyle="None", color="k", label="True (0/1)")
    ax2.set_ylabel("True label")
    ax2.set_ylim(-0.1, 1.1)

    fig.autofmt_xdate()
    ax1.set_title(f"{model_name} – {split_name}")

    textstr = (
        f"acc={metrics['accuracy']:.3f}\n"
        f"bACC={metrics['bacc']:.3f}\n"
        f"F1={metrics['f1']:.3f}\n"
        f"prec={metrics['precision']:.3f}\n"
        f"rec={metrics['recall']:.3f}\n"
        f"AUC={metrics['auc']:.3f}"
    )
    fig.text(0.99, 0.01, textstr, ha="right", va="bottom", fontsize=9,
             bbox=dict(boxstyle="round", alpha=0.3))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"daily_prob_{model_name}_{split_name}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()


# =============================================================================
# Phase 2: start time model (train on positive days, infer operationally on predicted days)
# =============================================================================

def hour_to_unit_circle(h_arr: np.ndarray):
    angle = 2.0 * np.pi * (h_arr / 24.0)
    return np.sin(angle), np.cos(angle)


def unit_circle_to_hour(sin_arr: np.ndarray, cos_arr: np.ndarray):
    r = np.sqrt(sin_arr ** 2 + cos_arr ** 2)
    sin_norm = sin_arr / np.maximum(r, 1e-6)
    cos_norm = cos_arr / np.maximum(r, 1e-6)
    angle = np.arctan2(sin_norm, cos_norm)  # [-pi, pi]
    angle = np.mod(angle, 2.0 * np.pi)      # [0, 2pi)
    return 24.0 * angle / (2.0 * np.pi)


def train_phase2_start_time(df_daily: pd.DataFrame, cutoff_date: pd.Timestamp, model_dir: str, tag: str):
    """
    Train Phase 2 on positive days before cutoff_date. Returns a callable predictor:
        pred_start_hour = f(X_features)
    Also saves models to disk.
    """
    metrics_rows = []

    df_pos = df_daily[(df_daily["y_start_today"] == 1) & (~df_daily["first_start_hour"].isna())].copy()
    if df_pos.empty:
        print("[Phase 2] No positive days with valid start hour. Skipping.")
        return None, metrics_rows

    df_train = df_pos[df_pos["day"] < cutoff_date].copy()
    df_test = df_pos[df_pos["day"] >= cutoff_date].copy()

    if len(df_train) < 5:
        print("[Phase 2] Warning: very few positive training samples; results may be unstable.")

    X_train = df_train[PHASE2_FEATURE_COLUMNS].values.astype(np.float32)
    y_train_h = df_train["first_start_hour"].values.astype(np.float32)

    X_test = df_test[PHASE2_FEATURE_COLUMNS].values.astype(np.float32)
    y_test_h = df_test["first_start_hour"].values.astype(np.float32)

    if START_TIME_MODE.lower() == "regression":
        y_sin, y_cos = hour_to_unit_circle(y_train_h)

        reg_sin = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        reg_cos = XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        reg_sin.fit(X_train, y_sin)
        reg_cos.fit(X_train, y_cos)

        def predict_fn(X: np.ndarray) -> np.ndarray:
            s = reg_sin.predict(X)
            c = reg_cos.predict(X)
            return unit_circle_to_hour(s, c)

        # Evaluation on positive test (only where truth exists)
        if len(df_test) > 0:
            pred_test = predict_fn(X_test)
            diff_c = circular_diff_hours(pred_test, y_test_h)
            mae_c = float(np.mean(diff_c))
            rmse_c = float(np.sqrt(np.mean(diff_c ** 2)))
            r2 = float(r2_score(y_test_h, pred_test)) if len(df_test) >= 2 else float("nan")
        else:
            mae_c, rmse_c, r2 = float("nan"), float("nan"), float("nan")

        metrics_rows.append({
            "model": "XGBRegressor_phase2_circ",
            "mode": "regression",
            "split": "test_pos",
            "mae_hour_circ": mae_c,
            "rmse_hour_circ": rmse_c,
            "r2": r2,
            "n_samples": int(len(df_test)),
        })

        ensure_dir(model_dir)
        joblib.dump(reg_sin, os.path.join(model_dir, f"phase2_reg_sin_{tag}.joblib"))
        joblib.dump(reg_cos, os.path.join(model_dir, f"phase2_reg_cos_{tag}.joblib"))
        return predict_fn, metrics_rows

    elif START_TIME_MODE.lower() == "classification":
        bin_edges = np.array(START_TIME_BINS, dtype=float)
        n_bins = len(bin_edges) - 1
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        def hour_to_bin(h_arr):
            idx = np.digitize(h_arr, bin_edges, right=False) - 1
            idx = np.clip(idx, 0, n_bins - 1)
            return idx.astype(int)

        y_train_bin = hour_to_bin(y_train_h)

        clf2 = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=n_bins,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        clf2.fit(X_train, y_train_bin)

        def predict_fn(X: np.ndarray) -> np.ndarray:
            prob = clf2.predict_proba(X)
            pred_bin = np.argmax(prob, axis=1)
            return bin_centers[pred_bin]

        if len(df_test) > 0:
            pred_test = predict_fn(X_test)
            diff_c = circular_diff_hours(pred_test, y_test_h)
            mae_c = float(np.mean(diff_c))
            rmse_c = float(np.sqrt(np.mean(diff_c ** 2)))
            acc_bins = float(accuracy_score(hour_to_bin(y_test_h), hour_to_bin(pred_test)))
        else:
            mae_c, rmse_c, acc_bins = float("nan"), float("nan"), float("nan")

        metrics_rows.append({
            "model": "XGBClassifier_phase2_bins",
            "mode": "classification",
            "split": "test_pos",
            "mae_hour_circ": mae_c,
            "rmse_hour_circ": rmse_c,
            "acc_bins": acc_bins,
            "n_samples": int(len(df_test)),
        })

        ensure_dir(model_dir)
        joblib.dump(clf2, os.path.join(model_dir, f"phase2_cls_{tag}.joblib"))
        return predict_fn, metrics_rows

    else:
        print(f"[Phase 2] Invalid START_TIME_MODE='{START_TIME_MODE}'. Skipping.")
        return None, metrics_rows


# =============================================================================
# Phase 3: features + models (k-NN or Random Forest)
# =============================================================================

def build_phase3_feature_matrix(df_subset: pd.DataFrame, start_hour_col: str) -> np.ndarray:
    """
    Phase 3 feature vector:
      [start_hour, sin(start_hour), cos(start_hour)] + PHASE3_BASE_FEATURE_COLUMNS
    """
    if df_subset.empty:
        return np.empty((0, 3 + len(PHASE3_BASE_FEATURE_COLUMNS)), dtype=float)

    start_hour = df_subset[start_hour_col].astype(float).values
    start_hour = np.nan_to_num(start_hour, nan=0.0)

    angle = 2.0 * np.pi * (start_hour / 24.0)
    start_sin = np.sin(angle)
    start_cos = np.cos(angle)

    base_feats = df_subset[PHASE3_BASE_FEATURE_COLUMNS].astype(float).values
    return np.column_stack([start_hour, start_sin, start_cos, base_feats])


def train_phase3_models(df_daily: pd.DataFrame, cutoff_date: pd.Timestamp, model_dir: str, tag: str):
    """
    Train Phase 3 on positive days before cutoff_date (truth exists).
    Returns a predictor:
        pred_energy, pred_duration = f(X_raw_features)
    """
    df_train = df_daily[
        (df_daily["y_start_today"] == 1)
        & (~df_daily["first_start_hour"].isna())
        & (df_daily["day"] < cutoff_date)
        & (df_daily["first_energy_kwh"].notna())
        & (df_daily["first_duration_h"].notna())
    ].copy()

    if df_train.empty:
        raise ValueError("Phase 3: no positive training days before cutoff.")

    # During training, we use TRUE start hour because it exists on positive days.
    X_raw = build_phase3_feature_matrix(df_train, start_hour_col="first_start_hour")
    y_energy = df_train["first_energy_kwh"].astype(float).values
    y_duration = df_train["first_duration_h"].astype(float).values

    ensure_dir(model_dir)

    if PHASE3_METHOD in ["knn_mean", "knn_distance"]:
        # Standardize for Euclidean distance
        feat_mean = X_raw.mean(axis=0)
        feat_std = X_raw.std(axis=0)
        feat_std = np.where(feat_std == 0.0, 1.0, feat_std)
        X_scaled = (X_raw - feat_mean) / feat_std

        payload = {
            "method": PHASE3_METHOD,
            "k": PHASE3_KNN_K,
            "eps": PHASE3_KNN_EPS,
            "power": PHASE3_KNN_POWER,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "X_train_scaled": X_scaled,
            "y_energy": y_energy,
            "y_duration": y_duration,
        }
        joblib.dump(payload, os.path.join(model_dir, f"phase3_knn_{tag}.joblib"))

        def predict_fn(X_raw_one_or_many: np.ndarray):
            if X_raw_one_or_many.ndim == 1:
                X_raw_one_or_many_2d = X_raw_one_or_many.reshape(1, -1)
            else:
                X_raw_one_or_many_2d = X_raw_one_or_many

            Xs = (X_raw_one_or_many_2d - feat_mean) / feat_std
            e_out = []
            d_out = []

            for i in range(Xs.shape[0]):
                fv = Xs[i, :]
                dists = np.linalg.norm(X_scaled - fv, axis=1)
                k_eff = min(PHASE3_KNN_K, len(dists))
                nn_idx = np.argsort(dists)[:k_eff]

                if PHASE3_METHOD == "knn_mean":
                    w = np.ones(k_eff, dtype=float) / max(k_eff, 1)
                else:
                    dd = dists[nn_idx]
                    w = 1.0 / np.power(dd + PHASE3_KNN_EPS, PHASE3_KNN_POWER)
                    w = w / np.sum(w) if np.sum(w) > 0 else np.ones(k_eff) / max(k_eff, 1)

                e_out.append(float(np.sum(w * y_energy[nn_idx])))
                d_out.append(float(np.sum(w * y_duration[nn_idx])))

            return np.array(e_out, dtype=float), np.array(d_out, dtype=float)

        return predict_fn

    elif PHASE3_METHOD == "rf":
        rf_e = RandomForestRegressor(
            n_estimators=PHASE3_RF_N_ESTIMATORS,
            max_depth=PHASE3_RF_MAX_DEPTH,
            min_samples_leaf=PHASE3_RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        rf_d = RandomForestRegressor(
            n_estimators=PHASE3_RF_N_ESTIMATORS,
            max_depth=PHASE3_RF_MAX_DEPTH,
            min_samples_leaf=PHASE3_RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        rf_e.fit(X_raw, y_energy)
        rf_d.fit(X_raw, y_duration)

        joblib.dump(rf_e, os.path.join(model_dir, f"phase3_rf_energy_{tag}.joblib"))
        joblib.dump(rf_d, os.path.join(model_dir, f"phase3_rf_duration_{tag}.joblib"))

        def predict_fn(X_raw_one_or_many: np.ndarray):
            if X_raw_one_or_many.ndim == 1:
                X2 = X_raw_one_or_many.reshape(1, -1)
            else:
                X2 = X_raw_one_or_many
            e = rf_e.predict(X2).astype(float)
            d = rf_d.predict(X2).astype(float)
            return e, d

        return predict_fn

    else:
        raise ValueError(f"Invalid PHASE3_METHOD='{PHASE3_METHOD}'.")


def plot_phase3_examples(df_examples: pd.DataFrame,
                         output_dir: str,
                         tag: str,
                         num_examples: int = PHASE3_NUM_EXAMPLES,
                         start_hour_col: str = "pred_start_hour"):
    """
    Plot example days (only where true exists) showing:
      - True interval (first_start_hour + first_duration_h)
      - Pred interval (pred_start_hour + pred_duration_h)
    """
    ensure_dir(output_dir)
    if df_examples.empty:
        print("[Phase 3] No examples to plot.")
        return

    df_sorted = df_examples.sort_values("day").reset_index(drop=True)
    n = min(num_examples, len(df_sorted))

    for i in range(n):
        row = df_sorted.iloc[i]
        day0 = pd.to_datetime(row["day"])

        true_start = float(row["first_start_hour"])
        true_dur = float(row["first_duration_h"])
        true_energy = float(row["first_energy_kwh"])

        pred_start = float(row[start_hour_col])
        pred_dur = float(row["pred_duration_h"])
        pred_energy = float(row["pred_energy_kwh"])

        true_end = true_start + true_dur
        pred_end = pred_start + pred_dur
        horizon = max(24.0, max(true_end, pred_end) * 1.1)

        fig, ax = plt.subplots(figsize=(10, 3.8))

        tracks = [
            ("true", true_start, true_dur, true_energy),
            ("pred", pred_start, pred_dur, pred_energy),
        ]
        y_positions = [0, 1]
        for (lbl, st, dur, en), y in zip(tracks, y_positions):
            st_c = max(0.0, st)
            en_c = min(horizon, st + dur)
            width = max(0.0, en_c - st_c)
            ax.barh(y=y, width=width, left=st_c, height=0.6, alpha=0.6)
            ax.text(st_c + width / 2.0, y, f"{lbl} E={en:.1f}",
                    ha="center", va="center", fontsize=8, color="black")

        ax.set_yticks(y_positions)
        ax.set_yticklabels(["true", "pred"])
        ax.set_xlim(0.0, horizon)
        ax.set_xlabel("Hours since day start (00:00)")
        ax.grid(axis="x", alpha=0.3)
        ax.set_title(f"Phase 3 example – {tag} – {day0.date()}")

        out_path = os.path.join(output_dir, f"phase3_example_{tag}_{day0.strftime('%Y%m%d')}_idx{i}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)


# =============================================================================
# Selected KPI computation (ONLY the chosen KPI set)
# =============================================================================

def compute_selected_kpis(df_test_all: pd.DataFrame) -> dict:
    """
    Compute ONLY the selected KPI set.

    Required columns in df_test_all (test days only):
      - day
      - y_true (0/1) actual session-day
      - pred_act (0/1) predicted session-day (Stage 1 decision)
      - true_start_hour (NaN if no session)
      - pred_start_hour (NaN if not predicted / not available)
      - true_duration_h (0 if no session)
      - pred_duration_h (0 if not predicted / not available)
      - true_energy_kwh (0 if no session)
      - pred_energy_kwh (0 if not predicted / not available)
    """
    y_true = df_test_all["y_true"].values.astype(int)
    y_pred = df_test_all["pred_act"].values.astype(int)

    # Confusion counts (internal)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n_true_days = int(np.sum(y_true == 1))

    # 1) Operational Precision (OP) [Stage 1]
    op = float(tp / max(tp + fp, 1))

    # 2) Operational Recall (OR) [Stage 1]
    orc = float(tp / max(tp + fn, 1))

    # Define operationally aligned set D_op:
    # days where a true session exists AND the pipeline predicted a session-day AND start time is available
    mask_dop = (
        (y_true == 1)
        & (y_pred == 1)
        & (~df_test_all["true_start_hour"].isna())
        & (~df_test_all["pred_start_hour"].isna())
    )

    # Signed circular start-time error (hours) on D_op
    if np.any(mask_dop):
        s_true = df_test_all.loc[mask_dop, "true_start_hour"].values.astype(float)
        s_pred = df_test_all.loc[mask_dop, "pred_start_hour"].values.astype(float)
        dS = circular_signed_error_hours(s_pred, s_true)  # pred - true in [-12,12]
    else:
        dS = np.array([], dtype=float)

    # 3) Early/Late Rate (ELR) [Stage 2]
    # Materially early/late defined by ELR_TOL_HOURS
    if dS.size > 0:
        elr_late = float(np.mean(dS > ELR_TOL_HOURS))
        elr_early = float(np.mean(dS < -ELR_TOL_HOURS))
    else:
        elr_late = float("nan")
        elr_early = float("nan")

    # 4) Quantile Error Band (QEB) for Start [Stage 2]
    if dS.size > 0:
        qeb_q10 = float(np.nanquantile(dS, QEB_Q_LOW))
        qeb_q50 = float(np.nanquantile(dS, QEB_Q_MED))
        qeb_q90 = float(np.nanquantile(dS, QEB_Q_HIGH))
    else:
        qeb_q10 = float("nan")
        qeb_q50 = float("nan")
        qeb_q90 = float("nan")

    # 5) Under/Over Duration Rate (UDR / ODR) [Stage 3]
    if np.any(mask_dop):
        d_true = df_test_all.loc[mask_dop, "true_duration_h"].values.astype(float)
        d_pred = df_test_all.loc[mask_dop, "pred_duration_h"].values.astype(float)
        d_pred = clamp_nonnegative(d_pred)
        dD = d_pred - d_true
        udr = float(np.mean(dD < -DUR_TOL_HOURS))
        odr = float(np.mean(dD > DUR_TOL_HOURS))
    else:
        udr = float("nan")
        odr = float("nan")
        d_true = np.array([], dtype=float)
        d_pred = np.array([], dtype=float)

    # 6) Duration Ratio Bias (DRB) [Stage 3]
    if d_true.size > 0:
        drb = float(np.nanmedian(d_pred / (d_true + RATIO_EPS)))
    else:
        drb = float("nan")

    # 7) Session Coverage Rate (SCR) [Stages 1–3]
    # Covered day: true session-day, predicted session-day, start time within ±SCR_TOL_HOURS
    if n_true_days > 0:
        mask_cover = (y_true == 1) & (y_pred == 1) & (~df_test_all["pred_start_hour"].isna()) & (~df_test_all["true_start_hour"].isna())
        if np.any(mask_cover):
            s_true_c = df_test_all.loc[mask_cover, "true_start_hour"].values.astype(float)
            s_pred_c = df_test_all.loc[mask_cover, "pred_start_hour"].values.astype(float)
            abs_err = circular_diff_hours(s_pred_c, s_true_c)
            covered = int(np.sum(abs_err <= SCR_TOL_HOURS))
        else:
            covered = 0
        scr = float(covered / max(n_true_days, 1))
    else:
        scr = float("nan")

    # Energy arrays
    e_true_all = df_test_all["true_energy_kwh"].values.astype(float)
    e_pred_all = df_test_all["pred_energy_kwh"].values.astype(float)
    e_pred_all = clamp_nonnegative(e_pred_all)

    # Predicted energy is considered available only when the pipeline produced a session prediction with a start hour
    pred_energy_pipeline = np.where(
        (y_pred == 1) & (~df_test_all["pred_start_hour"].isna()),
        e_pred_all,
        0.0,
    )

    # 8) Under/Over-forecast Energy Share (UES / OES) [Stage 3]
    # Computed on D_op (true session-day with operational prediction available)
    if np.any(mask_dop):
        e_true = df_test_all.loc[mask_dop, "true_energy_kwh"].values.astype(float)
        e_pred = clamp_nonnegative(df_test_all.loc[mask_dop, "pred_energy_kwh"].values.astype(float))
        e_under = float(np.sum(np.maximum(e_true - e_pred, 0.0)))
        e_over = float(np.sum(np.maximum(e_pred - e_true, 0.0)))
        denom_e = float(np.sum(e_true))
        ues = float(e_under / max(denom_e, 1e-9))
        oes = float(e_over / max(denom_e, 1e-9))
    else:
        ues = float("nan")
        oes = float("nan")
        e_true = np.array([], dtype=float)
        e_pred = np.array([], dtype=float)

    # 9) Energy Ratio Bias (ERB) [Stage 3]
    if e_true.size > 0:
        erb = float(np.nanmedian(e_pred / (e_true + RATIO_EPS)))
    else:
        erb = float("nan")

    # 10) Energy Not Served (ENS, ENS_rate) [Stages 1–3]
    # ENS sums the *uncovered* energy on true session-days:
    # ENS = Σ max(0, E_true - E_pred_pipeline)
    ens = float(np.sum(np.maximum(e_true_all - pred_energy_pipeline, 0.0)))
    total_true_energy = float(np.sum(e_true_all))
    ens_rate = float(ens / max(total_true_energy, 1e-9))

    return {
        # Stage 1
        "operational_precision": op,
        "operational_recall": orc,

        # Stage 2
        "elr_early": elr_early,
        "elr_late": elr_late,
        "qeb_start_q10_h": qeb_q10,
        "qeb_start_q50_h": qeb_q50,
        "qeb_start_q90_h": qeb_q90,

        # Stage 3
        "udr": udr,
        "odr": odr,
        "drb": drb,
        "ues": ues,
        "oes": oes,
        "erb": erb,

        # Pipeline
        "scr_tol_hours": float(SCR_TOL_HOURS),
        "scr": scr,
        "ens_kwh": ens,
        "ens_rate": ens_rate,
    }


# =============================================================================
# Per-user pipeline
# =============================================================================

def run_user_pipeline(condo_id: int, user_id: int) -> dict:
    set_seed(RANDOM_SEED)

    tag = f"condo_{condo_id}_user_{user_id}"
    results_dir = os.path.join(RESULTS_BASE_DIR, f"condo_{condo_id}", f"user_{user_id}")
    model_dir = os.path.join(MODEL_BASE_DIR, f"condo_{condo_id}", f"user_{user_id}")
    figures_dir = os.path.join(FIGURES_BASE_DIR, f"condo_{condo_id}", f"user_{user_id}")

    ensure_dir(results_dir)
    ensure_dir(model_dir)
    ensure_dir(figures_dir)

    # --- Load sessions and build daily dataset ---
    df_sessions = load_sessions(condo_id, user_id, DATA_DIR)
    df_daily = build_daily_dataset(df_sessions)

    # Save daily dataset for inspection
    df_daily.to_csv(os.path.join(results_dir, f"daily_dataset_{tag}.csv"), index=False)

    # --- Report computed vs used features (visibility as requested) ---
    computed_cols = set(df_daily.columns.tolist())
    used_cols = set(PHASE1_FEATURE_COLUMNS) | set(PHASE2_FEATURE_COLUMNS) | set(PHASE3_BASE_FEATURE_COLUMNS) | {
        "y_start_today", "first_start_hour", "first_duration_h", "first_energy_kwh"
    }
    computed_but_unused = sorted(list(computed_cols - used_cols))
    with open(os.path.join(results_dir, f"computed_but_unused_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write("Computed but currently unused columns:\n")
        for c in computed_but_unused:
            f.write(f"- {c}\n")

    # --- Phase 1: build sequences ---
    X_daily = df_daily[PHASE1_FEATURE_COLUMNS].values.astype(np.float32)
    y_daily = df_daily["y_start_today"].values.astype(np.int32)
    day_array = df_daily["day"].values

    X_seq, y_seq, day_seq = build_daily_sequences(X_daily, y_daily, day_array, LOOKBACK_DAYS)
    (X_train, y_train), (X_val, y_val), (X_test, y_test, days_test) = split_train_val_test_sequences(
        X_seq, y_seq, day_seq, CUTOFF_DATE
    )

    scaler, X_train_s, X_val_s, X_test_s = scale_feature_sequences(X_train, X_val, X_test)

    # Flatten for XGBoost
    n_train, n_val, n_test = X_train_s.shape[0], X_val_s.shape[0], X_test_s.shape[0]
    lookback, n_features = X_train_s.shape[1], X_train_s.shape[2]
    X_train_flat = X_train_s.reshape(n_train, lookback * n_features)
    X_val_flat = X_val_s.reshape(n_val, lookback * n_features)
    X_test_flat = X_test_s.reshape(n_test, lookback * n_features)

    # --- Phase 1: XGBoost classifier ---
    xgb1 = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb1.fit(X_train_flat, y_train)

    y_prob_val = xgb1.predict_proba(X_val_flat)[:, 1]
    y_prob_test = xgb1.predict_proba(X_test_flat)[:, 1]

    thr, bacc_val = find_best_threshold_bacc(y_val, y_prob_val)
    metrics_phase1_val = evaluate_classifier(y_val, y_prob_val, thr)
    metrics_phase1_test = evaluate_classifier(y_test, y_prob_test, thr)

    joblib.dump(xgb1, os.path.join(model_dir, f"phase1_xgb_{tag}.joblib"))

    # Save Phase 1 predictions (test)
    df_test_phase1 = pd.DataFrame({
        "day": pd.to_datetime(days_test),
        "y_true": y_test.astype(int),
        "prob": y_prob_test.astype(float),
    })
    df_test_phase1["pred_act"] = (df_test_phase1["prob"] >= thr).astype(int)
    df_test_phase1["thr"] = float(thr)
    df_test_phase1.to_csv(os.path.join(results_dir, f"phase1_test_predictions_{tag}.csv"), index=False)

    # Phase 1 plots
    plot_roc_curve_model(y_test, y_prob_test, "phase1_xgb", "test", figures_dir)
    plot_daily_probabilities(pd.to_datetime(days_test), y_prob_test, y_test, thr,
                             "phase1_xgb", metrics_phase1_test, "test", figures_dir)

    # Save Phase 1 metrics table
    pd.DataFrame([
        {"split": "val", **metrics_phase1_val},
        {"split": "test", **metrics_phase1_test},
    ]).to_csv(os.path.join(results_dir, f"metrics_phase1_{tag}.csv"), index=False)

    # --- Phase 2: train on positive days (before cutoff), evaluate on positive test days ---
    phase2_predict_fn, metrics_phase2_rows = train_phase2_start_time(df_daily, CUTOFF_DATE, model_dir, tag)
    if metrics_phase2_rows:
        pd.DataFrame(metrics_phase2_rows).to_csv(os.path.join(results_dir, f"metrics_phase2_{tag}.csv"), index=False)

    # --- Operational inference dataset for test days (ALL test days) ---
    df_test_days = pd.DataFrame({"day": pd.to_datetime(days_test)})
    df_test_days = df_test_days.merge(
        df_daily[["day", "y_start_today", "first_start_hour", "first_energy_kwh", "first_duration_h"]],
        on="day",
        how="left",
    )
    df_test_days = df_test_days.merge(
        df_test_phase1[["day", "prob", "pred_act"]],
        on="day",
        how="left",
    )
    df_test_days.rename(columns={
        "y_start_today": "y_true",
        "first_start_hour": "true_start_hour",
        "first_energy_kwh": "true_energy_kwh",
        "first_duration_h": "true_duration_h",
    }, inplace=True)

    # --- Phase 2 operational start time prediction on days where Phase 1 predicts a session-day ---
    df_test_days["pred_start_hour"] = np.nan
    if phase2_predict_fn is not None:
        mask_pred = df_test_days["pred_act"] == 1
        if np.any(mask_pred):
            X2_oper = df_daily.set_index("day").loc[df_test_days.loc[mask_pred, "day"], PHASE2_FEATURE_COLUMNS].values.astype(np.float32)
            pred_h = phase2_predict_fn(X2_oper)
            df_test_days.loc[mask_pred, "pred_start_hour"] = pred_h.astype(float)

    df_test_days.to_csv(os.path.join(results_dir, f"phase2_operational_start_{tag}.csv"), index=False)

    # --- Phase 3: train + operational inference (energy/duration) ---
    df_test_days["pred_energy_kwh"] = 0.0
    df_test_days["pred_duration_h"] = 0.0

    phase3_predict_fn = None
    try:
        phase3_predict_fn = train_phase3_models(df_daily, CUTOFF_DATE, model_dir, tag)
    except ValueError as e:
        print(f"[Phase 3] Skipping training for {tag}: {e}")

    if phase3_predict_fn is not None:
        mask_pred = (df_test_days["pred_act"] == 1) & (~df_test_days["pred_start_hour"].isna())
        if np.any(mask_pred):
            # Build temp df aligned with df_daily to reuse feature computation
            df_tmp = df_daily.set_index("day").loc[df_test_days.loc[mask_pred, "day"]].reset_index()
            df_tmp = df_tmp.merge(df_test_days.loc[mask_pred, ["day", "pred_start_hour"]], on="day", how="left")

            X3_raw = build_phase3_feature_matrix(df_tmp, start_hour_col="pred_start_hour")
            e_pred, d_pred = phase3_predict_fn(X3_raw)

            # Clamp to nonnegative for operational outputs
            e_pred = clamp_nonnegative(e_pred)
            d_pred = clamp_nonnegative(d_pred)

            df_test_days.loc[mask_pred, "pred_energy_kwh"] = e_pred
            df_test_days.loc[mask_pred, "pred_duration_h"] = d_pred

    # Save Phase 3 operational session-level CSV (only predicted days with start hour)
    df_sessions_pred = df_test_days[(df_test_days["pred_act"] == 1) & (~df_test_days["pred_start_hour"].isna())].copy()
    if not df_sessions_pred.empty:
        df_sessions_pred["start_time"] = df_sessions_pred["day"] + pd.to_timedelta(df_sessions_pred["pred_start_hour"], unit="h")
        df_sessions_pred["end_time"] = df_sessions_pred["day"] + pd.to_timedelta(
            df_sessions_pred["pred_start_hour"] + df_sessions_pred["pred_duration_h"], unit="h"
        )
        df_sessions_pred["pred_end_hour"] = (df_sessions_pred["pred_start_hour"] + df_sessions_pred["pred_duration_h"]) % 24.0

        out_cols = [
            "day", "start_time", "end_time",
            "pred_start_hour", "pred_duration_h", "pred_energy_kwh", "pred_end_hour",
            "prob", "pred_act",
        ]
        df_sessions_pred[out_cols].to_csv(
            os.path.join(results_dir, f"phase3_sessions_{PHASE3_METHOD}_{tag}.csv"),
            index=False
        )

    # Phase 3 evaluation metrics (kept as-is; not part of the KPI summary)
    df_eval3 = df_test_days[(df_test_days["y_true"] == 1) & (df_test_days["pred_act"] == 1) & (~df_test_days["pred_start_hour"].isna())].copy()
    if not df_eval3.empty:
        mae_e = float(mean_absolute_error(df_eval3["true_energy_kwh"], df_eval3["pred_energy_kwh"]))
        rmse_e = float(np.sqrt(mean_squared_error(df_eval3["true_energy_kwh"], df_eval3["pred_energy_kwh"])))
        r2_e = float(r2_score(df_eval3["true_energy_kwh"], df_eval3["pred_energy_kwh"])) if len(df_eval3) >= 2 else float("nan")

        mae_d = float(mean_absolute_error(df_eval3["true_duration_h"], df_eval3["pred_duration_h"]))
        rmse_d = float(np.sqrt(mean_squared_error(df_eval3["true_duration_h"], df_eval3["pred_duration_h"])))
        r2_d = float(r2_score(df_eval3["true_duration_h"], df_eval3["pred_duration_h"])) if len(df_eval3) >= 2 else float("nan")

        pd.DataFrame([{
            "phase3_method": PHASE3_METHOD,
            "mae_energy_kwh": mae_e,
            "rmse_energy_kwh": rmse_e,
            "r2_energy": r2_e,
            "mae_duration_h": mae_d,
            "rmse_duration_h": rmse_d,
            "r2_duration": r2_d,
            "n_samples": int(len(df_eval3)),
        }]).to_csv(os.path.join(results_dir, f"metrics_phase3_{PHASE3_METHOD}_{tag}.csv"), index=False)

        plot_phase3_examples(
            df_examples=df_eval3.rename(columns={"pred_start_hour": "pred_start_hour"}).merge(
                df_daily[["day", "first_start_hour", "first_duration_h", "first_energy_kwh"]],
                on="day", how="left"
            ),
            output_dir=figures_dir,
            tag=tag,
            num_examples=PHASE3_NUM_EXAMPLES,
            start_hour_col="pred_start_hour",
        )

    # --- Selected KPI set (ONLY) ---
    kpis = compute_selected_kpis(df_test_days)

    # Save per-user KPI row
    kpi_row = {
        "condo_id": int(condo_id),
        "user_id": int(user_id),
        "phase3_method": PHASE3_METHOD,
        "start_time_mode": START_TIME_MODE,
        "lookback_days": int(LOOKBACK_DAYS),
        "cutoff_date": str(CUTOFF_DATE),
        "phase1_thr": float(thr),
        "phase1_bacc_val": float(bacc_val),
        **kpis,
    }
    pd.DataFrame([kpi_row]).to_csv(os.path.join(results_dir, f"selected_kpis_{PHASE3_METHOD}_{tag}.csv"), index=False)

    return kpi_row


# =============================================================================
# Main: multi-user loop + aggregate summary
# =============================================================================

def main():
    set_seed(RANDOM_SEED)

    # Resolve user list
    if AUTO_DISCOVER_USERS:
        users = discover_user_ids(CONDO_ID, DATA_DIR)
    else:
        users = USER_IDS

    if users is None or len(users) == 0:
        raise ValueError("No users configured/found. Set USER_IDS or enable AUTO_DISCOVER_USERS.")

    # Save a config snapshot for reproducibility
    ensure_dir(RESULTS_BASE_DIR)
    cfg_path = os.path.join(RESULTS_BASE_DIR, f"run_config_condo_{CONDO_ID}.txt")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write("Run configuration\n")
        f.write(f"CONDO_ID={CONDO_ID}\n")
        f.write(f"USER_IDS={users}\n")
        f.write(f"CUTOFF_DATE={CUTOFF_DATE}\n")
        f.write(f"LOOKBACK_DAYS={LOOKBACK_DAYS}\n")
        f.write(f"START_TIME_MODE={START_TIME_MODE}\n")
        f.write(f"PHASE3_METHOD={PHASE3_METHOD}\n")
        f.write(f"PHASE3_KNN_K={PHASE3_KNN_K}\n")
        f.write("\nKPI settings\n")
        f.write(f"SCR_TOL_HOURS={SCR_TOL_HOURS}\n")
        f.write(f"ELR_TOL_HOURS={ELR_TOL_HOURS}\n")
        f.write(f"DUR_TOL_HOURS={DUR_TOL_HOURS}\n")
        f.write(f"QEB_Q_LOW={QEB_Q_LOW}\n")
        f.write(f"QEB_Q_MED={QEB_Q_MED}\n")
        f.write(f"QEB_Q_HIGH={QEB_Q_HIGH}\n")
        f.write("\nFeature lists\n")
        f.write(f"PHASE1_FEATURE_COLUMNS={PHASE1_FEATURE_COLUMNS}\n")
        f.write(f"PHASE2_FEATURE_COLUMNS={PHASE2_FEATURE_COLUMNS}\n")
        f.write(f"PHASE3_BASE_FEATURE_COLUMNS={PHASE3_BASE_FEATURE_COLUMNS}\n")

    all_rows = []
    for uid in users:
        print(f"\n==============================")
        print(f"Running user: condo={CONDO_ID}, user={uid}")
        print(f"==============================")
        row = run_user_pipeline(CONDO_ID, uid)
        all_rows.append(row)

    # Aggregate KPI summary across users
    df_all = pd.DataFrame(all_rows)
    out_sum = os.path.join(RESULTS_BASE_DIR, f"selected_kpis_summary_condo_{CONDO_ID}_{PHASE3_METHOD}.csv")
    df_all.to_csv(out_sum, index=False)
    print(f"\nSaved aggregated KPI summary to: {out_sum}")


if __name__ == "__main__":
    main()
