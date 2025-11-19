import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------ FONT CONFIG ------------------
plt.rcParams.update({
    "font.size": 14,            # base font size
    "axes.titlesize": 15,       # subplot titles
    "axes.labelsize": 13,       # x/y labels
    "xtick.labelsize": 13,      # x ticks
    "ytick.labelsize": 13,      # y ticks
    "legend.fontsize": 13,      # legend
    "figure.titlesize": 20      # super-title (if any)
})

# ------------------ CONFIG ------------------
ECON_RESULTS_DIR = Path("src/predictions")
ML_RESULTS_DIR   = Path("src/predictions")

ECON_MODELS = ["EGARCH", "DB", "QR"]
ML_MODELS   = ["CatBoost", "LGBM", "XGB"]

SPECS = {
    "IV":   "STANDARDIZED_IV",
    "FULL": "STANDARDIZED_IV_IS_IK_Slope",
}

ALPHAS = [0.010, 0.025, 0.050, 0.950, 0.975, 0.990]

DATE_START = "2014-12-31"
DATE_END   = "2019-01-07"


# ------------------ LOSS FUNCTIONS ------------------
def fz_loss(r, VaR, ES, q):
    L = (r < VaR).astype(int)
    return -L * (VaR - r) / (q * ES) + VaR / ES + np.log(-ES) - 1


def al_loss(r, VaR, ES, q):
    # kept for completeness, not used in plotting
    L = (r < VaR).astype(int)
    return -np.log((q - 1) / ES) - (r - VaR) * (q - L) / (q * ES)


# ------------------ COLUMN NAME HANDLERS ------------------
def colmap_standard(a):
    return f"Quantile_{a:.3f}", f"ES_{a:.3f}"


def colmap_db(a):
    # e.g. 0.010 -> "0.01", 0.950 -> "0.95"
    a_str = f"{a:.3f}".rstrip("0").rstrip(".")
    return f"DB_{a_str}", f"DB_ES_{a_str}"


# ------------------ LOAD ECONOMETRIC LOSSES ------------------
def load_econ_losses(model, spec_key):
    filename = f"{model}_{SPECS[spec_key]}.csv"
    path = ECON_RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df[(df["Date"] >= DATE_START) & (df["Date"] <= DATE_END)].copy()

    # True return
    if "TrueY" in df.columns:
        true_ret = df["TrueY"]
    elif "LogReturn" in df.columns:
        true_ret = df["LogReturn"]
    else:
        raise KeyError(f"No TrueY or LogReturn column in {filename}")

    out = {"Date": df["Date"]}

    for a in ALPHAS:
        # DB has different column naming
        if model == "DB":
            qcol, ecol = colmap_db(a)
        else:
            qcol, ecol = colmap_standard(a)

        if qcol not in df.columns or ecol not in df.columns:
            raise KeyError(f"Missing {qcol}/{ecol} in file {filename}")

        r = true_ret.copy()
        VaR = df[qcol].copy()
        ES = df[ecol].copy()

        # mirror right tail to left tail
        q_eff = a
        if a > 0.5:
            r, VaR, ES = -r, -VaR, -ES
            q_eff = 1 - a

        out[f"FZ_{a:.3f}"] = fz_loss(r, VaR, ES, q_eff)
        out[f"AL_{a:.3f}"] = al_loss(r, VaR, ES, q_eff)

    return pd.DataFrame(out).set_index("Date")


def avg_econ_losses(spec_key):
    dfs = [load_econ_losses(model, spec_key) for model in ECON_MODELS]
    df = pd.concat(dfs).groupby(level=0).mean()
    return df.sort_index()


# ------------------ LOAD ML LOSSES ------------------
def load_ml_losses(model, spec_key):
    filename = f"{model}_{SPECS[spec_key]}.csv"
    path = ML_RESULTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing ML results file: {path}")

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df[(df["Date"] >= DATE_START) & (df["Date"] <= DATE_END)].copy()

    if "TrueY" not in df.columns:
        raise KeyError(f"{filename} missing TrueY column")

    r_true = df["TrueY"]

    out = {"Date": df["Date"]}

    for a in ALPHAS:
        qcol = f"Quantile_{a:.3f}"
        ecol = f"ES_{a:.3f}"

        if qcol not in df.columns or ecol not in df.columns:
            raise KeyError(f"Missing {qcol}/{ecol} in {filename}")

        r = r_true.copy()
        VaR = df[qcol].copy()
        ES = df[ecol].copy()

        q_eff = a
        if a > 0.5:
            r, VaR, ES = -r, -VaR, -ES
            q_eff = 1 - a

        out[f"FZ_{a:.3f}"] = fz_loss(r, VaR, ES, q_eff)
        out[f"AL_{a:.3f}"] = al_loss(r, VaR, ES, q_eff)

    return pd.DataFrame(out).set_index("Date")


def avg_ml_losses(spec_key):
    dfs = [load_ml_losses(model, spec_key) for model in ML_MODELS]
    df = pd.concat(dfs).groupby(level=0).mean()
    return df.sort_index()


# ------------------ MAIN ------------------
if __name__ == "__main__":
    # Average losses for IV and FULL specs
    econ_iv   = avg_econ_losses("IV")
    econ_full = avg_econ_losses("FULL")

    ml_iv     = avg_ml_losses("IV")
    ml_full   = avg_ml_losses("FULL")

    # Use common date index (in case of tiny misalignments)
    common_index = econ_iv.index.intersection(econ_full.index)\
                                 .intersection(ml_iv.index)\
                                 .intersection(ml_full.index)

    econ_iv   = econ_iv.loc[common_index]
    econ_full = econ_full.loc[common_index]
    ml_iv     = ml_iv.loc[common_index]
    ml_full   = ml_full.loc[common_index]

    # Positive ⇒ FULL better (lower loss) for BOTH groups
    diff_econ = (econ_full - econ_iv).cumsum()
    diff_ml   = (ml_full - ml_iv).cumsum()

    # Pairs of ES levels (left tail mirrored from right tail)
    pairs = [(0.010, 0.990), (0.025, 0.975), (0.050, 0.950)]

    # 3 rows (quantile pairs) × 2 columns (ECON vs ML)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))

    color_left  = "#5DADE2"  # blue
    color_right = "#EC6D33"  # orange

    # X-axis ticks based on common index
    start_year = common_index.min().year
    end_year   = common_index.max().year
    years      = np.arange(start_year, end_year + 1)
    year_ticks = [pd.Timestamp(f"{y}-01-01") for y in years]

    for row, (aL, aR) in enumerate(pairs):
        # ----- LEFT COLUMN: ECONOMETRIC MODELS -----
        ax_e = axes[row, 0]
        ax_e.plot(common_index, diff_econ[f"FZ_{aL:.3f}"], color=color_left,  lw=1.5)
        ax_e.plot(common_index, diff_econ[f"FZ_{aR:.3f}"], color=color_right, lw=1.5)
        ax_e.axhline(0, color="gray", lw=1.2, ls="--")

        if row == 0:
            ax_e.set_title("Econometric models (FZ loss)")

        if row == 1:
            ax_e.set_ylabel("Loss differential")

        ax_e.legend([f"{aL*100:.1f}%", f"{aR*100:.1f}%"],
                    loc="upper left", frameon=False)

        ax_e.set_xticks(year_ticks)
        ax_e.set_xticklabels(years)
        ax_e.set_xlim(common_index.min(), common_index.max())

        # adjust y-lims if you want tighter range:
        ax_e.set_ylim(-40, 100)

        # ----- RIGHT COLUMN: ML MODELS -----
        ax_m = axes[row, 1]
        ax_m.plot(common_index, diff_ml[f"FZ_{aL:.3f}"], color=color_left,  lw=1.5)
        ax_m.plot(common_index, diff_ml[f"FZ_{aR:.3f}"], color=color_right, lw=1.5)
        ax_m.axhline(0, color="gray", lw=1.2, ls="--")

        if row == 0:
            ax_m.set_title("Machine learning models (FZ loss)")

        ax_m.legend([f"{aL*100:.1f}%", f"{aR*100:.1f}%"],
                    loc="upper left", frameon=False)

        ax_m.set_xticks(year_ticks)
        ax_m.set_xticklabels(years)
        ax_m.set_xlim(common_index.min(), common_index.max())
        ax_m.set_ylim(-40, 100)

    # Shared formatting
    for ax_row in axes:
        for ax in ax_row:
            ax.set_xlabel("Year")
            ax.grid(False)

    plt.tight_layout()
    plt.show()
