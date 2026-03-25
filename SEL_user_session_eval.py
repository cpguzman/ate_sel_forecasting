# evaluate_users.py
# Short script to flag evaluable users based on:
#   - >= 80 sessions BEFORE cutoff
#   - >= 20 sessions AFTER cutoff
#
# Notes:
# - Counts are based on session start_time (not end_time).
# - Users with missing files or parsing errors are marked as NOT evaluable.

import os
import pandas as pd

# -----------------------------
# Configuration (edit as needed)
# -----------------------------
DATA_DIR = os.path.join("data", "mobility_dataset")
CSV_TEMPLATE = "condo_{condo_id}_user_{user_id}_Session.csv"
CUTOFF_DATE = pd.Timestamp("2025-02-01 00:00:00")

MIN_SESSIONS_BEFORE = 80
MIN_SESSIONS_AFTER = 20

OUTPUT_CSV = "user_evaluable_flags.csv"

# -----------------------------
# Condo/user lists
# -----------------------------
CONDOS_PLUG = {
    2: [6, 7, 8, 10, 11, 12, 54, 55, 58, 98, 368, 374, 467],
    3: [16, 18, 95],
    4: [20, 21, 22, 23, 24, 25, 27, 28, 31, 68, 69, 71, 81, 82, 83, 93, 351, 431, 432, 433, 453],
    5: [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 91, 102, 304, 305, 546],
    24: [322, 323, 324],
}

CONDOS_USERS_WB = {
    2: [372],
    3: [14, 17, 50, 61, 358, 445, 578],
}

CONDOS_USERS_PLG_WB = {
    2: [366],
    4: [26, 29, 30],
}

# -----------------------------
# Helpers
# -----------------------------
def get_device_type(condo_id: int, user_id: int) -> str:
    """Return device_type based on dictionaries."""
    if user_id in CONDOS_USERS_WB.get(condo_id, []):
        return "wallbox"
    if user_id in CONDOS_USERS_PLG_WB.get(condo_id, []):
        return "plug_to_wallbox"
    if user_id in CONDOS_PLUG.get(condo_id, []):
        return "plug"
    return "unknown"

def load_sessions(condo_id: int, user_id: int) -> pd.DataFrame:
    """Load and validate the session file for a given user."""
    path = os.path.join(DATA_DIR, CSV_TEMPLATE.format(condo_id=condo_id, user_id=user_id))
    df = pd.read_csv(path, parse_dates=["start_time", "end_time"])
    if "start_time" not in df.columns:
        raise ValueError("Missing required column: start_time")
    df = df.sort_values("start_time").reset_index(drop=True)
    return df

def all_condo_users() -> list[tuple[int, int]]:
    """Union of all condo/user pairs across dictionaries."""
    pairs = set()
    for d in (CONDOS_PLUG, CONDOS_USERS_WB, CONDOS_USERS_PLG_WB):
        for c, users in d.items():
            for u in users:
                pairs.add((int(c), int(u)))
    return sorted(pairs)

# -----------------------------
# Main
# -----------------------------
rows = []
for condo_id, user_id in all_condo_users():
    device_type = get_device_type(condo_id, user_id)
    path = os.path.join(DATA_DIR, CSV_TEMPLATE.format(condo_id=condo_id, user_id=user_id))

    row = {
        "condo_id": condo_id,
        "user_id": user_id,
        "device_type": device_type,
        "file_path": path,
        "file_exists": os.path.exists(path),
        "cutoff_date": str(CUTOFF_DATE),
        "n_sessions_before_cutoff": None,
        "n_sessions_after_cutoff": None,
        "evaluable": False,
        "reason": "",
    }

    if not row["file_exists"]:
        row["reason"] = "missing_file"
        rows.append(row)
        continue

    try:
        df = load_sessions(condo_id, user_id)

        # Count sessions by start_time relative to cutoff
        n_before = int((df["start_time"] < CUTOFF_DATE).sum())
        n_after = int((df["start_time"] >= CUTOFF_DATE).sum())

        row["n_sessions_before_cutoff"] = n_before
        row["n_sessions_after_cutoff"] = n_after

        row["evaluable"] = (n_before >= MIN_SESSIONS_BEFORE) and (n_after >= MIN_SESSIONS_AFTER)
        if not row["evaluable"]:
            if n_before < MIN_SESSIONS_BEFORE and n_after < MIN_SESSIONS_AFTER:
                row["reason"] = "insufficient_before_and_after"
            elif n_before < MIN_SESSIONS_BEFORE:
                row["reason"] = "insufficient_before"
            else:
                row["reason"] = "insufficient_after"

    except Exception as e:
        row["reason"] = "read_or_validation_error"
        row["error_message"] = repr(e)

    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv(OUTPUT_CSV, index=False)

# Quick printout
print(f"Saved: {OUTPUT_CSV}")
print("Counts:")
print(out["evaluable"].value_counts(dropna=False))
print("\nNot evaluable (first 20):")
print(out.loc[~out["evaluable"], ["condo_id", "user_id", "device_type", "n_sessions_before_cutoff", "n_sessions_after_cutoff", "reason"]].head(20))
