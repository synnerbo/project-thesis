import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
DB_FILE = "src/alex/results/DB_STANDARDIZED_IV.csv"
LGBM_FILE = "src/alex/results/LGBM_STANDARDIZED_IV_IS_IK_Slope.csv"

QUANTILES = [0.01, 0.025, 0.05, 0.99, 0.975, 0.95]

DB_ES_COL = {
    0.01: "DB_ES_0.01",
    0.025: "DB_ES_0.025",
    0.05: "DB_ES_0.05",
    0.95: "DB_ES_0.95",
    0.975: "DB_ES_0.975",
    0.99: "DB_ES_0.99"
}

LGBM_ES_COL = {
    0.01: "ES_0.010",
    0.025: "ES_0.025",
    0.05: "ES_0.050",
    0.95: "ES_0.950",
    0.975: "ES_0.975",
    0.99: "ES_0.990"
}

# ------------------ HELPERS ------------------
def historical_es(returns, q):
    q_tau = np.quantile(returns, q)
    if q < 0.5:
        return returns[returns < q_tau].mean()
    else:
        return returns[returns > q_tau].mean()

def hedge_ratio_eq34(ES_pred, L):
    raw = (ES_pred - L) / ES_pred
    return np.clip(np.where(raw > 0, raw, 0.0), 0, 1)

def realized_es(returns, q):
    q_tau = np.quantile(returns, q)
    if q < 0.5:
        return returns[returns < q_tau].mean()
    else:
        return returns[returns > q_tau].mean()


# ------------------ LOAD ------------------
df_db = pd.read_csv(DB_FILE)
df_lgbm = pd.read_csv(LGBM_FILE)

df = pd.merge(df_db, df_lgbm, on="Date")
returns_true = df["TrueY"].values


# ------------------ FIGURE ------------------
fig, axes = plt.subplots(2, 3, figsize=(14, 10))

# Make background pure white
fig.patch.set_facecolor('white')
for ax in axes.flatten():
    ax.set_facecolor('white')     # remove subplot background
    ax.grid(False)                 # remove gridlines
    ax.tick_params(axis='both', which='both', direction='out')

for idx, q in enumerate(QUANTILES):
    ax = axes[idx // 3, idx % 3]

    ES_db = df[DB_ES_COL[q]].values
    ES_lgbm = df[LGBM_ES_COL[q]].values
    ES_hist = historical_es(returns_true, q)

    span = 0.5 * abs(ES_hist)
    L_grid = np.linspace(ES_hist - span, ES_hist + span, 140)

    db_vals = []
    lgbm_vals = []

    for L in L_grid:
        H_db = hedge_ratio_eq34(ES_db, L)
        H_lgbm = hedge_ratio_eq34(ES_lgbm, L)
        db_vals.append(realized_es(returns_true * (1 - H_db), q))
        lgbm_vals.append(realized_es(returns_true * (1 - H_lgbm), q))

    # --- Plot ---
    ax.plot(L_grid, db_vals, color="#5DADE2", label="DB-IV")
    ax.plot(L_grid, lgbm_vals, color="#EC6D33", label="LGBM-IV_IS_IK_Slope")

    ax.plot(L_grid, L_grid, "--", color="black", label="Accepted Loss")
    ax.axvline(ES_hist, linestyle=":", color="black", label="Historical ES")

    tail = "Left Tail" if q < 0.5 else "Right Tail"
    ax.set_title(f"{q*100}% ES")

    ax.set_xlabel("Accepted Loss (L)")
    ax.set_ylabel("Realized ES")

# ------------------ LEGEND ------------------
handles, labels = [], []
for ax in fig.axes:
    h, l = ax.get_legend_handles_labels()
    for x, y in zip(h, l):
        if y not in labels:
            handles.append(x)
            labels.append(y)

fig.legend(handles, labels, loc="lower center",
           ncol=4, frameon=False, fontsize=13,
           bbox_transform=fig.transFigure)

fig.tight_layout(rect=[0, 0.07, 1, 1])
plt.show()
