from arch.bootstrap import MCS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import re

# ===============================================================
# FZ and AL loss functions (UNCHANGED)
# ===============================================================
def fz_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    L = (returns < VaR).astype(int)
    term1 = -L * (VaR - returns) / (quantile * ES)
    term2 = VaR / ES
    term3 = np.log(-ES)
    return term1 + term2 + term3 - 1

def al_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    L = (returns < VaR).astype(int)
    term1 = -np.log((quantile - 1) / ES)
    term2 = -(returns - VaR) * (quantile - L) / (quantile * ES)
    return term1 + term2


# ===============================================================
# CONFIG
# ===============================================================
models = ["QR", "DB", "EGARCH", "CatBoost", "XGB", "LGBM"]
feature_specs = ["IV", "IV_IS", "IV_IK", "IV_Slope", "IV_IS_IK_Slope"]

results_dir = "src/predictions/"

alphas = [0.01, 0.025, 0.05, 0.95, 0.975, 0.99]  # both tails

loss_data = {}

# ===============================================================
# Helper for DB column resolution
# ===============================================================
def resolve_db_col(alpha, prefix, df):
    cands = [
        f"{prefix}_{alpha:.3f}",
        f"{prefix}_{alpha:.2f}",
        f"{prefix}_{alpha:.3f}".rstrip("0").rstrip(".")
    ]
    for c in cands:
        if c in df.columns:
            return c
    return None

def resolve_db_es_col(alpha, prefix, df):
    cands = [
        f"{prefix}_ES_{alpha:.3f}",
        f"{prefix}_ES_{alpha:.2f}",
        f"{prefix}_ES_{alpha:.3f}".rstrip("0").rstrip(".")
    ]
    for c in cands:
        if c in df.columns:
            return c
    return None


# ===============================================================
# MAIN LOOP: LOAD FILES + COMPUTE LEFT + RIGHT TAIL LOSSES
# ===============================================================
for model in models:
    for spec in feature_specs:

        fname = f"{model}_STANDARDIZED_{spec}.csv"

        fpath = os.path.join(results_dir, fname)
        if not os.path.exists(fpath):
            print(f"⚠️ Missing file: {fname} — skipping")
            continue

        df = pd.read_csv(fpath, parse_dates=["Date"])

        # returns column:
        returns = df["TrueY"].values if "TrueY" in df.columns else df["LogReturn"].values
        dates = df["Date"]

        for alpha in alphas:

            # DB naming differences
            if model == "DB":
                q_col = resolve_db_col(alpha, "DB", df)
                es_col = resolve_db_es_col(alpha, "DB", df)
            else:
                q_col = f"Quantile_{alpha:.3f}"
                es_col = f"ES_{alpha:.3f}"

            if q_col not in df.columns or es_col not in df.columns:
                print(f"⚠️ Missing quantile columns for alpha={alpha} in {fname}")
                continue

            VaR = df[q_col].copy()
            ES  = df[es_col].copy()
            r   = returns.copy()

            alpha_adj = alpha
            right_tail = False

            # Flip for right tail, but still compute its OWN metric
            if alpha > 0.5:
                right_tail = True
                r = -r
                VaR = -VaR
                ES = -ES
                alpha_adj = 1 - alpha   # e.g. 0.95 → 0.05

            # Compute losses (math unchanged)
            fz_vals = fz_loss(r, VaR, ES, quantile=alpha_adj)
            al_vals = al_loss(r, VaR, ES, quantile=alpha_adj)

            col_name = f"{model}_{spec}"

            # Clean vectors
            r_np = np.asarray(r).reshape(-1)
            fz_vals = np.asarray(fz_vals).reshape(-1)
            al_vals = np.asarray(al_vals).reshape(-1)
            dates_idx = pd.to_datetime(dates, errors="coerce")

            mask = (~dates_idx.isna()) & np.isfinite(fz_vals) & np.isfinite(al_vals)
            fz_vals, al_vals, dates_idx = fz_vals[mask], al_vals[mask], dates_idx[mask]

            suffix = int(alpha_adj * 100)  # 0.01→1, 0.025→2, 0.05→5

            # ===== NEW: STORE BOTH TAILS =====
            if not right_tail:
                names = {
                    f"FZ0_{suffix}": fz_vals,
                    f"AL_{suffix}":  al_vals
                }
            else:
                names = {
                    f"FZ0R_{suffix}": fz_vals,
                    f"ALR_{suffix}":  al_vals
                }

            for loss_name, values in names.items():
                df_new = pd.DataFrame({col_name: values}, index=dates_idx)
                df_new = df_new[~df_new.index.duplicated(keep="first")]

                if loss_name not in loss_data:
                    loss_data[loss_name] = df_new
                else:
                    loss_data[loss_name] = loss_data[loss_name].join(df_new, how="outer")


print("Finished computing both left & right tail FZ/AL losses.")


# ===============================================================
# MCS PROCEDURE (UNCHANGED)
# ===============================================================
mcs_alpha_levels = [0.05, 0.25]  # 95% and 75%
loss_fns = list(loss_data.keys())
mcs_results = {}

for alpha in mcs_alpha_levels:
    results_df = None

    for metric in loss_fns:
        df_losses = loss_data[metric].copy().dropna(how="any", axis=0)
        df_losses = df_losses.loc[:, df_losses.nunique() > 1]  # drop constant

        if df_losses.shape[1] < 2:
            print(f"Skipping {metric}: not enough models.")
            continue

        models_valid = df_losses.columns.tolist()
        if results_df is None:
            results_df = pd.DataFrame(index=models_valid, columns=loss_fns)

        loss_matrix = df_losses.to_numpy()
        T = loss_matrix.shape[0]
        block_len = int(np.sqrt(T))

        mcs = MCS(
            loss_matrix,
            size=alpha,
            reps=500,            # you can increase to 1000 later
            block_size=block_len,
            bootstrap="stationary",
            method="max",
        )
        mcs.compute()

        included = [df_losses.columns[i] for i in mcs.included]

        for m in df_losses.columns:
            results_df.loc[m, metric] = (m in included)

    mcs_results[alpha] = results_df


# ===============================================================
# CLEAN STRUCTURED SUMMARY FOR BOTH TAILS
# ===============================================================

LEFT_ORDER  = ["FZ0_1", "AL_1", "FZ0_2", "AL_2", "FZ0_5", "AL_5"]
RIGHT_ORDER = ["FZ0R_1", "ALR_1", "FZ0R_2", "ALR_2", "FZ0R_5", "ALR_5"]

LEFT_LABEL = {
    "FZ0_1": ("FZ", "1%"),
    "AL_1":  ("AL", "1%"),
    "FZ0_2": ("FZ", "2.5%"),
    "AL_2":  ("AL", "2.5%"),
    "FZ0_5": ("FZ", "5%"),
    "AL_5":  ("AL", "5%"),
}
RIGHT_LABEL = {
    "FZ0R_1": ("FZ", "99%"),
    "ALR_1":  ("AL", "99%"),
    "FZ0R_2": ("FZ", "97.5%"),
    "ALR_2":  ("AL", "97.5%"),
    "FZ0R_5": ("FZ", "95%"),
    "ALR_5":  ("AL", "95%"),
}

COL_WIDTH = 18

for alpha_mcs, df in mcs_results.items():
    if df is None:
        continue

    conf = 1 - alpha_mcs

    # ---------------- LEFT TAIL ----------------
    print(f"\n=== MCS SUMMARY (Left Tail, {conf:.0%} confidence) ===")
    left_cols = [c for c in LEFT_ORDER if c in df.columns]

    header = ["Model"] + [f"{LEFT_LABEL[c][0]} ({LEFT_LABEL[c][1]})" for c in left_cols]
    print("".join(h.ljust(COL_WIDTH) for h in header))
    print("-" * (len(header) * COL_WIDTH))

    for model_name in df.index:
        row = [model_name]
        for c in left_cols:
            row.append(str(bool(df.loc[model_name, c])))
        print("".join(r.ljust(COL_WIDTH) for r in row))

    # ---------------- RIGHT TAIL ----------------
    print(f"\n=== MCS SUMMARY (Right Tail, {conf:.0%} confidence) ===")
    right_cols = [c for c in RIGHT_ORDER if c in df.columns]

    header = ["Model"] + [f"{RIGHT_LABEL[c][0]} ({RIGHT_LABEL[c][1]})" for c in right_cols]
    print("".join(h.ljust(COL_WIDTH) for h in header))
    print("-" * (len(header) * COL_WIDTH))

    for model_name in df.index:
        row = [model_name]
        for c in right_cols:
            val = df.loc[model_name, c] if c in df.columns else False
            row.append(str(bool(val)))
        print("".join(r.ljust(COL_WIDTH) for r in row))


# ===============================================================
# SAVE THE 75% MCS RESULTS TO CSV
# ===============================================================
output_dir = "notebooks_local/mcs_results"
os.makedirs(output_dir, exist_ok=True)

for alpha_mcs, df in mcs_results.items():
    conf = 1 - alpha_mcs
    if conf == 0.75:    # Save only 75% MCS results
        out_path = os.path.join(output_dir, "MCS_75_results.csv")

        # Convert True/False to int (1/0) or keep as True/False
        df.to_csv(out_path)

        print(f"\nSaved 75% MCS results → {out_path}\n")

