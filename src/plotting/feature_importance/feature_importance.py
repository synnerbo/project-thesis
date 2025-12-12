# src/plotting/feature_importance/feature_importance.py

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =====================================================================
# CONFIG
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Map generic feature names to readable labels
FEATURE_NAME_MAP = {
    "Feature_0": "IV",
    "Feature_1": "IS",
    "Feature_2": "IK",
    "Feature_3": "Slope"
}

# Fixed colors for readable labels
FEATURE_COLORS = {
    "IV": "#EC6D33",
    "IS": "#5DADE2",
    "IK": "#187E37",
    "Slope": "#9C29BE",
}

# Model --> file structure
MODEL_CONFIG = {
    "QREG": {
        "subdir": "QR_feature_importance",
        "fname": "feature_importance_QR_IV_IS_IK_Slope.csv",
        "alpha_col": "Tau",
    },
    "XGB": {
        "subdir": "xgb_feature_importance",
        "fname": "feature_importance_IV_IS_IK_Slope.csv",
        "alpha_col": "Alpha",
    },
    "CAT": {
        "subdir": "catboost_feature_importance",
        "fname": "feature_importance_catboost_IV_IS_IK_Slope.csv",
        "alpha_col": "Alpha",
    },
    "EGARCH": {
        "subdir": "EGARCH_feature_importance",
        "fname": "feature_importance_EGARCH_IV_IS_IK_Slope.csv",
        "alpha_col": None,
    },
}

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 11,
        "figure.titlesize": 20,
    }
)

# =====================================================================
# DATA LOADER
# =====================================================================

def load_feature_data(model: str, target_alpha: float):
    cfg = MODEL_CONFIG[model]
    path = PROJECT_ROOT / "src" / "save_models" / cfg["subdir"] / cfg["fname"]

    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    df = df[df["Date"] >= pd.Timestamp("2014-12-31")]

    alpha_col = cfg["alpha_col"]

    # EGARCH: no alpha dimension --> return full DF as-is
    if alpha_col is None:
        return df, ""

    if alpha_col not in df.columns:
        raise KeyError(
            f"Model {model} expected alpha column '{alpha_col}', "
            f"but columns are {list(df.columns)}"
        )

    # pick closest alpha
    unique_alphas = np.sort(df[alpha_col].astype(float).unique())
    idx = np.argmin(np.abs(unique_alphas - target_alpha))
    chosen_alpha = unique_alphas[idx]

    sub = df[df[alpha_col].astype(float) == chosen_alpha].copy()

    return sub, f"{chosen_alpha:.3f}"

# =====================================================================
# MAIN FIGURE
# =====================================================================

def main():
    
    panels = [
        ("XGB",    0.025, "XGBoost - VaR 2.5%"),
        ("XGB",    0.975, "XGBoost - VaR 97.5%"),
        ("CAT",    0.025, "CatBoost - VaR 2.5%"),
        ("CAT",    0.975, "CatBoost - VaR 97.5%"),
        ("QREG",   0.025, "QR - VaR 2.5%"),
        ("QREG",   0.975, "QR - VaR 97.5%"),
        ("EGARCH", 0.025, "EGARCH - VaR 2.5%"),
        ("EGARCH", 0.975, "EGARCH - VaR 97.5%"),
    ]

    n_rows, n_cols = 4, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 14),
                             sharex=True, sharey=True)

    for idx, (model, alpha, title) in enumerate(panels):
        row = idx // n_cols
        col = idx % n_cols

        ax = axes[row, col]
        sub, alpha_str = load_feature_data(model, alpha)

        # Ensure we always work with readable feature names for color + legend
        sub = sub.copy()
        sub["Feature_readable"] = sub["Feature"].map(
            lambda f: FEATURE_NAME_MAP.get(f, f)
        )

        for feat_readable in sorted(sub["Feature_readable"].unique()):
            s = sub[sub["Feature_readable"] == feat_readable]

            color = FEATURE_COLORS.get(feat_readable, "#000000")  
            ax.plot(
                s["Date"],
                s["share"],
                label=feat_readable,
                color=color,
                linewidth=1.7,
            )

        ax.set_title(title, pad=8)

        if col == 0:
            ax.set_ylabel("Feature importance")

        if row == n_rows - 1:
            ax.set_xlabel("Year")

        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        ax.legend(
            loc="upper right",
            bbox_to_anchor=(1, 1),   # freeze legend in the corner
            borderaxespad=0.5,
            frameon=False,
        )


    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
