# ml_feature_importance_plot.py
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as mdates

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURE_NAME_MAP = {
    "Feature_0": "IV",
    "Feature_1": "IS",
    "Feature_2": "IK",
    "Feature_3": "Slope",
}

# --- colors ---
feature_colors = {
    "IV": "#EC6D33",
    "IS": "#5DADE2",
    "IK": "#187E37",
    "Slope": "#9C29BE",
}

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.titlesize": 20
})


def load_feature_data(model: str, target_alpha: float):
    if model == "DB":
        subdir = "DB_feature_importance"
        fname = "feature_importance_DB_IV_IS_IK_Slope.csv"
    elif model == "lgbm":
        subdir = "lgbm_feature_importance"
        fname = "feature_importance_lgbm_IV_IS_IK_Slope.csv"
    else:
        raise ValueError("model must be 'DB' or 'lgbm'")

    csv_path = PROJECT_ROOT / "src" / "save_models" / subdir / fname
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df["Alpha"] = df["Alpha"].apply(lambda a: f"{float(a):.3f}")

    avail = sorted(df["Alpha"].unique().tolist())
    alpha_floats = np.array([float(a) for a in avail])
    idx = np.argmin(np.abs(alpha_floats - target_alpha))
    alpha_str = avail[idx]

    sub = df[df["Alpha"] == alpha_str].copy().sort_values("Date")
    sub = sub[sub["Date"] >= pd.Timestamp("2014-12-31")]

    if FEATURE_NAME_MAP:
        sub["Feature"] = sub["Feature"].map(lambda x: FEATURE_NAME_MAP.get(x, x))

    return sub, alpha_str


def main():
    panels = [
        ("lgbm", 0.025, "(a) LGBM IV-IS-IK-Slope 2.5%"),
        ("lgbm", 0.975, "(b) LGBM IV-IS-IK-Slope 97.5%"),
        ("DB",   0.025, "(c) DB IV-IS-IK-Slope 2.5%"),
        ("DB",   0.975, "(d) DB IV-IS-IK-Slope 97.5%"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)

    for idx, (model, target_alpha, title) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        sub, _ = load_feature_data(model, target_alpha)

        # ---- Plot features ----
        for feat in sorted(sub["Feature"].unique()):
            s = sub[sub["Feature"] == feat].sort_values("Date")
            ax.plot(s["Date"], s["share"], label=feat, color=feature_colors.get(feat))

        ax.set_title(title)

        # y-label only on left column
        if idx % 2 == 0:
            ax.set_ylabel("Feature importance")

        # x-label only on bottom row
        if idx // 2 == 1:
            ax.set_xlabel("Year")

        # ---- YEAR ticks only ----
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # ---- HORIZONTAL LEGEND ----
        ax.legend(
            loc="upper right",
            ncol=1,          # horizontal legend
            frameon=False,   # optional: cleaner look
            handlelength=2
        )

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
