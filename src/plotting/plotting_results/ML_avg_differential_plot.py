import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ---------- CONFIG ----------
BASE_SPEC = "IV"
ALT_SPEC  = "IV_IS_IK_Slope"
MODELS = ["CatBoost", "LightGBM", "XGBoost"]
RESULTS_DIR = Path("src/results")
ALPHAS = [0.010, 0.025, 0.050, 0.950, 0.975, 0.990]
DATE_START, DATE_END = "2014-12-31", "2019-01-07"

# ---------- LOSS FUNCTIONS ----------
def fz_loss(r, VaR, ES, q):
    L = (r < VaR).astype(int)
    term1 = -L * (VaR - r) / (q * ES)
    term2 = VaR / ES
    term3 = np.log(-ES)
    return term1 + term2 + term3 - 1

def al_loss(r, VaR, ES, q):
    L = (r < VaR).astype(int)
    term1 = -np.log((q - 1) / ES)
    term2 = -(r - VaR) * (q - L) / (q * ES)
    return term1 + term2

# ---------- LOAD + COMPUTE LOSSES ----------
def compute_model_losses(model, spec):
    path = RESULTS_DIR / f"{model}_{spec}.csv"
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df[(df["Date"] >= DATE_START) & (df["Date"] <= DATE_END)]
    out = {"Date": df["Date"]}

    for a in ALPHAS:
        q_col, es_col = f"Quantile_{a:.3f}", f"ES_{a:.3f}"
        if q_col not in df.columns or es_col not in df.columns:
            print(f"Missing {q_col} / {es_col} in {path.name}")
            continue

        r   = df["TrueY"].copy()
        VaR = df[q_col].copy()
        ES  = df[es_col].copy()

        # mirrored quantile only inside the loss function
        q_eff = a
        if a > 0.5:
            r, VaR, ES = -r, -VaR, -ES
            q_eff = 1 - a

        out[f"FZ_{a:.3f}"] = fz_loss(r, VaR, ES, q_eff)
        out[f"AL_{a:.3f}"] = al_loss(r, VaR, ES, q_eff)

    # return dataframe of daily losses (FZ and AL) for spesific model and spec
    return pd.DataFrame(out).set_index("Date")

# ---------- ENSEMBLE ----------
def avg_ml_losses(spec):
    dfs = [compute_model_losses(m, spec) for m in MODELS]
    # stack each model's losses, group by date, take mean
    df = pd.concat(dfs).groupby(level=0).mean()
    return df.sort_index()

# ===================== MAIN =====================
if __name__ == "__main__":
    # --- compute average losses for base and alt ---
    base = avg_ml_losses(BASE_SPEC)
    alt  = avg_ml_losses(ALT_SPEC)

    # base - alt: positive ⇒ ALT (IV_IS_IK_Slope) has lower loss = better
    diff = (base - alt).cumsum()

# ---------- PLOT: 3x2 MATRIX ----------
pairs = [(0.010, 0.990), (0.025, 0.975), (0.050, 0.950)]

fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True)

color_right  = "#f0a212fb"  # red (left tail)
color_left = "#3489dd"  # blue (right tail)

for row, (aL, aR) in enumerate(pairs):
    # === AL column (left) ===
    ax_al = axes[row, 0]
    ax_al.plot(diff.index, diff[f"AL_{aL:.3f}"], color=color_left,  lw=1.5)
    ax_al.plot(diff.index, diff[f"AL_{aR:.3f}"], color=color_right, lw=1.5)
    ax_al.axhline(0, color="black", lw=1.0, ls="--")

    if row == 0:
        ax_al.set_title("AL loss function")
    if row == 1:
        ax_al.set_ylabel("Loss differential")

    # local legend (e.g. “1% 99%”)
    ax_al.legend([f"{aL*100:.1f}%", f"{aR*100:.1f}%"],
                 loc="lower left", fontsize=8, frameon=False, ncol=2)

    # === FZ column (right) ===
    ax_fz = axes[row, 1]
    ax_fz.plot(diff.index, diff[f"FZ_{aL:.3f}"], color=color_left,  lw=1.5)
    ax_fz.plot(diff.index, diff[f"FZ_{aR:.3f}"], color=color_right, lw=1.5)
    ax_fz.axhline(0, color="black", lw=1.0, ls="--")

    if row == 0:
        ax_fz.set_title("FZ loss function")

    ax_fz.legend([f"{aL*100:.1f}%", f"{aR*100:.1f}%"],
                 loc="lower left", fontsize=8, frameon=False, ncol=2)

# Shared formatting
for ax_row in axes:
    for ax in ax_row:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xticks(pd.date_range(DATE_START, DATE_END, freq="YS"))
        ax.tick_params(axis="x", rotation=0)
        ax.set_xlabel("Year")  # <— add label for every subplot
        ax.grid(True, linestyle=":", linewidth=0.5)
        ax.relim()
        ax.autoscale(enable=True, axis="y")



# X-labels only on bottom row
for ax in axes[-1, :]:
    ax.set_xlabel("Year")

fig.suptitle(
    "Cumulative loss differentials — IV_IS_IK_Slope vs IV\n"
    "Positive values imply IV_IS_IK_Slope outperforms IV",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()
