from arch.bootstrap import MCS  # for Hansen et al. Model Confidence Set
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
 
# FZ loss and AL loss functions
def fz_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates the FZ loss, as specified by Patton et al. (2019).
 
    Args:
        returns: Array of returns.
        VaR: Value at Risk estimates for the quantile level (negative number = loss).
        ES: Expected Shortfall estimates for the quantile level (negative number = loss).
        quantile: Quantile level (lower quantile => bigger loss). **NB**: Not confidence level.
    """
    L = (returns < VaR).astype(int)
    term1 = -L * (VaR - returns) / (quantile * ES)
    term2 = VaR / ES
    term3 = np.log(-ES)
    return term1 + term2 + term3 - 1
 
def al_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates Assymetric Laplace Density log score, as introduced by Taylor (2017).
 
    Args:
        returns: Array of returns.
        VaR: Value at Risk estimates for the quantile level (negative number = loss).
        ES: Expected Shortfall estimates for the quantile level (negative number = loss).
        quantile: Quantile level. **NB**: Not confidence level.
    """
    L = (returns < VaR).astype(int)
    term1 = -np.log((quantile - 1) / ES)
    term2 = -(returns - VaR) * (quantile - L) / (quantile * ES)
    return term1 + term2
 
# --------------------------------------------------------------------
#  Model and specification setup
# --------------------------------------------------------------------
models = ["QR", "DB", "EGARCH", "CatBoost", "XGBoost", "LightGBM"]
feature_specs = ["IV", "IV_IS", "IV_IK", "IV_Slope", "IV_IS_IK_Slope"]
 
results_dir = "src/results/"  # directory with model outputs
 
alphas = [0.01, 0.025, 0.05, 0.95, 0.975, 0.99]  # tails of interest
 
# Storage: loss_data["FZ0_1"], loss_data["AL_1"], etc.
loss_data = {}
 
# --------------------------------------------------------------------
#  Loop through models and compute losses
# --------------------------------------------------------------------
for model in models:
    for spec in feature_specs:
        fname = f"{model}_{spec}.csv"
        fpath = os.path.join(results_dir, fname)
 
        if not os.path.exists(fpath):
            print(f"⚠️ Missing file: {fname} — skipping")
            continue
 
        df = pd.read_csv(fpath, parse_dates=["Date"])
        returns = df["LogReturn"].values if "LogReturn" in df.columns else df["TrueY"].values
        dates = df["Date"]
 
        # --- Loop through quantiles ---
        for alpha in alphas:
            # Handle column naming differences
            if model == "DB":
                # Some DB columns use 2 decimals (e.g., 0.95), others 3 (e.g., 0.025)
                q_candidates = [f"DB_{alpha:.3f}", f"DB_{alpha:.2f}"]
                es_candidates = [f"DB_ES_{alpha:.3f}", f"DB_ES_{alpha:.2f}"]
 
                # Pick whichever exists in the CSV
                q_col = next((c for c in q_candidates if c in df.columns), None)
                es_col = next((c for c in es_candidates if c in df.columns), None)
            else:
                q_col = f"Quantile_{alpha:.3f}"
                es_col = f"ES_{alpha:.3f}"
 
            if q_col not in df.columns or es_col not in df.columns:
                print(f"⚠️ Missing columns for alpha={alpha} in {fname}")
                continue
 
            VaR = df[q_col].copy()
            ES = df[es_col].copy()
            r = returns.copy()
            alpha_adj = alpha
 
            # --- Flip for right tail ---
            if alpha > 0.5:
                r = -r
                VaR = -VaR
                ES = -ES
                alpha_adj = 1 - alpha  # use mirrored quantile (e.g., 0.975 -> 0.025)
 
            # --- Compute losses ---
            print(f"\nChecking alpha={alpha:.3f} for {model}_{spec}")
            print("returns:", np.nanmin(r), np.nanmax(r))
            print("VaR:", np.nanmin(VaR), np.nanmax(VaR))
            print("ES:", np.nanmin(ES), np.nanmax(ES))
 
            fz_vals = fz_loss(r, VaR, ES, quantile=alpha_adj)
            al_vals = al_loss(r, VaR, ES, quantile=alpha_adj)
 
            print("  mean(FZ):", np.nanmean(fz_vals), "std:", np.nanstd(fz_vals))
            print("  mean(AL):", np.nanmean(al_vals), "std:", np.nanstd(al_vals))
            print("  sample FZ:", fz_vals[:5])
 
 
            col_name = f"{model}_{spec}"

            # Ensure numpy arrays of same length as dates
            r_np   = np.asarray(r).reshape(-1)
            VaR_np = np.asarray(VaR).reshape(-1)
            ES_np  = np.asarray(ES).reshape(-1)

            fz_vals = np.asarray(fz_loss(r_np, VaR_np, ES_np, quantile=alpha_adj)).reshape(-1)
            al_vals = np.asarray(al_loss(r_np, VaR_np, ES_np, quantile=alpha_adj)).reshape(-1)

            dates_idx = pd.to_datetime(dates, errors="coerce")

            # remove NaNs / infinities consistently
            mask = (~dates_idx.isna()) & np.isfinite(fz_vals) & np.isfinite(al_vals)
            dates_idx = dates_idx[mask]
            fz_vals = fz_vals[mask]
            al_vals = al_vals[mask]

            # Store only for left tail (avoid duplicates from mirrored right tail)
            if alpha <= 0.5:
                for loss_name, loss_vec in {
                    f"FZ0_{int(alpha_adj*100)}": fz_vals,
                    f"AL_{int(alpha_adj*100)}": al_vals,
                }.items():
                    # Build dataframe for this model/spec
                    df_new = pd.DataFrame(
                        {col_name: np.asarray(loss_vec)},
                        index=pd.DatetimeIndex(dates_idx)
                    )

                    # Drop duplicate timestamps just in case
                    df_new = df_new[~df_new.index.duplicated(keep="first")]

                    # Store into global dictionary (align on Date)
                    if loss_name not in loss_data:
                        loss_data[loss_name] = df_new
                    else:
                        loss_data[loss_name] = loss_data[loss_name].join(df_new, how="outer")

                    # optional: small print to confirm
                    print(f"Stored {col_name} into {loss_name} | rows={len(df_new)} "
                        f"| non-na={df_new[col_name].notna().sum()}")


            
 
print("✅ Finished computing FZ0 and AL losses for all models/specs.")
 
mcs_alpha_levels = [0.05, 0.25]  # 95% and 75% MCS
loss_fns = list(loss_data.keys())  # e.g. ['FZ0_1', 'FZ0_25', 'FZ0_5', 'AL_1', 'AL_25', 'AL_5', ...]
mcs_results = {}
 
for alpha in mcs_alpha_levels:
    results_df = None
 
    for metric in loss_fns:
        df_losses = loss_data[metric].copy().dropna(how="any", axis=0)
 
        for k, v in loss_data.items():
            print(k, v.shape)
 
        print(metric, df_losses.nunique().describe())
 
        # Drop degenerate columns (constant losses)
        df_losses = df_losses.loc[:, df_losses.nunique() > 1]
 
        if df_losses.shape[1] < 2:
            print(f"⚠️ Skipping {metric}: fewer than 2 valid models.")
            continue
 
        models = df_losses.columns.tolist()
        if results_df is None:
            results_df = pd.DataFrame(index=models, columns=loss_fns)
 
        # Prepare loss matrix
        loss_matrix = df_losses.to_numpy()
        T = loss_matrix.shape[0]
        block_len = int(np.sqrt(T))
 
        # --- Run MCS procedure (Hansen et al., 2011) ---
        mcs = MCS(
            loss_matrix,
            size=alpha,
            reps=1000,
            block_size=block_len,
            bootstrap="stationary",
            method="max",  # conservative version
        )
        mcs.compute()
 
        included_models = [df_losses.columns[i] for i in mcs.included]
        print(f"{metric} | α={alpha}: included models ({len(included_models)}) -> {included_models}")
 
        # Record True/False for inclusion
        for model in df_losses.columns:
            results_df.loc[model, metric] = model in included_models
 
    mcs_results[alpha] = results_df
 
# --------------------------------------------------------------------
# Style & display results
# --------------------------------------------------------------------
try:
    from IPython.display import display
except ImportError:
    display = print  # fallback for non-interactive environments
 
def color_mcs_cells(val):
    if pd.isna(val):
        return "color: gray"
    elif val:
        return "color: gold"  # gold = included in MCS
    else:
        return ""
 
for alpha, df in mcs_results.items():
    conf = 1 - alpha
    print(f"\n=== Model Confidence Set results ({conf:.0%} confidence) ===")
    try:
        styled = df.style.applymap(color_mcs_cells)
        display(styled)
    except Exception as e:
        print(f"(Styling display failed: {e})")
        print(df)
 