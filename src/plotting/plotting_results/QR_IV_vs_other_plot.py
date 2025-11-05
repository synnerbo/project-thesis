# plot_benchmark_qr_vs_iv_fixed_matrix.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =========================== CONFIG ===========================
RESULTS_DIR = "src/predictions"
MODEL       = "QR"
BASELINE    = "IV"   # must exist as QR_IV.csv
ALPHA       = 0.050
ZOOM_START, ZOOM_END = "2014-12-31", "2019-01-07"

# Your explicit alternatives (exactly these)
ALTERNATIVES = [
    "IK", "IS", "Slope",
    "IK_Slope", "IS_Slope", "IS_IK"
]

SAVE_DIR = os.path.join("figures_model_diffs", f"{MODEL}_vs_{BASELINE}")
os.makedirs(SAVE_DIR, exist_ok=True)

# ======================== CORE FUNCTIONS ======================
def fz0_loss(r, q, es, a):
    L = (r < q).astype(int)
    return -L * (q - r) / (a * es) + q / es + np.log(-es) - 1

def find_q_es_cols(df, model, alpha):
    a3, a2 = f"{alpha:.3f}", f"{alpha:.2f}"
    if model == "DB":
        q_candidates  = [f"DB_{a3}", f"DB_{a2}"]
        es_candidates = [f"DB_ES_{a3}", f"DB_ES_{a2}"]
    else:
        q_candidates  = [f"Quantile_{a3}", f"Quantile_{a2}"]
        es_candidates = [f"ES_{a3}", f"ES_{a2}"]
    q_col  = next((c for c in q_candidates  if c in df.columns), None)
    es_col = next((c for c in es_candidates if c in df.columns), None)
    return q_col, es_col

def load_spec(model, spec, alpha, results_dir=RESULTS_DIR):
    fname = f"{model}_{spec}.csv"
    fpath = os.path.join(results_dir, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Missing file: {fname}")
    df = pd.read_csv(fpath, parse_dates=["Date"])
    y_col = "LogReturn" if "LogReturn" in df.columns else "TrueY"
    q_col, es_col = find_q_es_cols(df, model, alpha)
    if q_col is None or es_col is None:
        raise ValueError(f"{fname}: Missing VaR/ES columns for α={alpha}.")
    out = df[["Date", y_col, q_col, es_col]].copy()
    out.columns = ["Date", "Y", "Q", "ES"]
    return out

def align_two_specs(model, spec_left, spec_right, alpha):
    A = load_spec(model, spec_left, alpha)
    B = load_spec(model, spec_right, alpha)
    df = pd.merge(A, B, on="Date", suffixes=("_L", "_R"))
    if not np.allclose(df["Y_L"].values, df["Y_R"].values, equal_nan=False):
        if not np.allclose(df["Y_L"].values, df["Y_R"].values, rtol=0, atol=0):
            raise ValueError(f"{model}: misaligned TrueY/LogReturn series between specs.")
    df.rename(columns={"Y_L": "Y"}, inplace=True)
    df.drop(columns=["Y_R"], inplace=True)
    return df

def compute_losses(df, alpha):
    a = alpha if alpha <= 0.5 else 1 - alpha
    Y  = df["Y"].values
    QL = df["Q_L"].values
    EL = df["ES_L"].values
    QR = df["Q_R"].values
    ER = df["ES_R"].values

    if alpha > 0.5:
        Y, QL, EL, QR, ER = -Y, -QL, -EL, -QR, -ER

    loss_L = fz0_loss(Y, QL, EL, a)
    loss_R = fz0_loss(Y, QR, ER, a)

    cum_L = np.cumsum(loss_L)
    cum_R = np.cumsum(loss_R)

    out = df[["Date"]].copy()
    out["Loss_L"] = loss_L
    out["Loss_R"] = loss_R
    out["Cum_L"]  = cum_L
    out["Cum_R"]  = cum_R
    out["CumDiff"] = out["Cum_L"] - out["Cum_R"]
    out["Delta"]   = out["Loss_L"] - out["Loss_R"]
    return out

def quick_diagnostics(model, comp_df, spec_left, spec_right, alpha):
    mean_delta = float(np.nanmean(comp_df["Delta"]))
    final_gap  = float(comp_df["CumDiff"].iloc[-1])
    cov_L = (comp_df["Y"] < comp_df.get("Q_L", np.nan)).mean() if "Q_L" in comp_df else np.nan
    cov_R = (comp_df["Y"] < comp_df.get("Q_R", np.nan)).mean() if "Q_R" in comp_df else np.nan
    print(f"[{model}] {spec_left} vs {spec_right} @ α={alpha:.3f} | "
          f"mean Δloss={mean_delta:.5f} | final cum gap={final_gap:.2f} | "
          f"coverage L={cov_L:.3f}, R={cov_R:.3f}")
    return {
        "model": model, "alpha": alpha,
        "left": spec_left, "right": spec_right,
        "mean_delta_loss_left_minus_right": mean_delta,
        "final_cum_gap_left_minus_right": final_gap,
        "coverage_left": cov_L, "coverage_right": cov_R,
    }

# =========================== RUN =============================
if __name__ == "__main__":
    # basic check
    if not os.path.exists(os.path.join(RESULTS_DIR, f"{MODEL}_{BASELINE}.csv")):
        raise FileNotFoundError(f"Baseline file missing: {MODEL}_{BASELINE}.csv")

    summary = []
    grid_data = []  # store (alt, comp_with_Y_and_Qs) for matrix

    for alt in ALTERNATIVES:
        fn = os.path.join(RESULTS_DIR, f"{MODEL}_{alt}.csv")
        if not os.path.exists(fn):
            print(f"⚠️ Skipping missing alt file: {MODEL}_{alt}.csv")
            continue

        try:
            df_raw = align_two_specs(MODEL, BASELINE, alt, ALPHA)
        except (FileNotFoundError, ValueError) as e:
            print(f"⚠️ {e}")
            continue

        df_raw_diag = df_raw.copy()
        comp = compute_losses(df_raw, ALPHA)

        # attach Y and Qs for coverage diagnostics
        comp["Y"]   = df_raw_diag["Y"]
        comp["Q_L"] = df_raw_diag["Q_L"]
        comp["Q_R"] = df_raw_diag["Q_R"]

        diag = quick_diagnostics(MODEL, comp, BASELINE, alt, ALPHA)
        summary.append(diag)

        # store for combined 2x3 matrix
        grid_data.append((alt, comp))

    # ------- write summary CSV as before -------
    if summary:
        out_df = pd.DataFrame(summary)
        csv_path = os.path.join(
            SAVE_DIR,
            f"summary_{MODEL}_vs_{BASELINE}_alpha{ALPHA:.3f}.csv".replace(".", "")
        )
        out_df.to_csv(csv_path, index=False)
        print(f"Wrote summary: {csv_path}")
    else:
        print("No comparisons completed. Check file names/columns and α configuration.")

    # ================== 2 x 3 MATRIX FIGURE ====================
    if grid_data:
        # if you want only 3 at a time, slice here: grid_data[:3] or grid_data[3:6]
        subset = grid_data[3:6]  # second set of 3 alternatives
        n_alts = len(subset)

        n_cols = min(3, n_alts)
        n_rows = 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 6), sharex="col")
        if n_cols == 1:
            axes = np.array(axes).reshape(n_rows, 1)

        for j, (alt, comp) in enumerate(subset):
            df = comp[(comp["Date"] >= ZOOM_START) & (comp["Date"] <= ZOOM_END)].copy()

            # top row: cumulative losses
            ax_top = axes[0, j]
            ax_top.plot(df["Date"], df["Cum_L"], lw=2, label=f"{MODEL} + {BASELINE}")
            ax_top.plot(df["Date"], df["Cum_R"], lw=2, ls="--", label=f"{MODEL} + {alt}")
            ax_top.set_title(f"{BASELINE} vs {alt}", fontsize=10)
            ax_top.set_ylabel("Cumulative loss (↑ worse)")
            ax_top.grid(True, ls="--", lw=0.5, alpha=0.7)
            ax_top.legend(frameon=False, fontsize=8)

            # bottom row: cumulative difference
            ax_bot = axes[1, j]
            ax_bot.plot(df["Date"], df["CumDiff"], lw=1.6, color="tab:blue")
            ax_bot.axhline(0, color="gray", lw=0.8)
            ax_bot.set_ylabel(f"Δ cumulative\n({BASELINE} − {alt})")
            ax_bot.set_xlabel("Year")
            ax_bot.grid(True, ls="--", lw=0.5, alpha=0.7)

            # year ticks on both rows in this column
            for ax in (ax_top, ax_bot):
                ax.xaxis.set_major_locator(mdates.YearLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
                ax.set_xticks(pd.date_range(ZOOM_START, ZOOM_END, freq="YS"))
                ax.tick_params(axis="x", rotation=0)

        # if fewer than 3 alternatives, remove extra axes
        if n_cols < 3:
            for j in range(n_cols, 3):
                fig.delaxes(axes[0, j])
                fig.delaxes(axes[1, j])

        fig.suptitle(
            f"{MODEL}: Cumulative FZ₀ loss — {BASELINE} vs alternatives (α={ALPHA:.3f})\n"
            "Top: cumulative loss, bottom: Δ cumulative (base − alt)",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        matrix_path = os.path.join(
            SAVE_DIR,
            f"{MODEL}_2x3_matrix_alpha{ALPHA:.3f}.png".replace(".", "")
        )
        plt.savefig(matrix_path, dpi=160, bbox_inches="tight")
        plt.show()
        print(f"Saved combined 2x3 matrix: {matrix_path}")
