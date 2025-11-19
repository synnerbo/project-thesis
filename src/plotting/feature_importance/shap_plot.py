# scripts/shap_lgbm_var.py
import os
import json
import pathlib
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

# ====================== CONFIG ======================
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]

# Folder with text-models saved during training_lgbm_SHAP script
TRAINED_DIR  = PROJECT_ROOT / "trained"

# MUST match the VERSION used in the training script
VERSION_BASE = "IV_IS_IK_Slope"
VERSION      = VERSION_BASE + "_SHAP_v2"

# Data version – also used in SHAP cache folder name
DATA_VERSION = "wti"                      # or "brent" if you run Brent later

# VaR levels you want SHAP for
VAR_LEVELS = [0.025, 0.975]               # 2.5% and 97.5%

# SHAP bundles produced during training
EXPLAIN_DIR = (
    PROJECT_ROOT
    / "src"
    / "save_models"
    / "save_shap"
    / "lgbm"
    / f"lgbm_shap_{VERSION}_{DATA_VERSION}"
)
EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)

# Date window (inclusive) — must match what you cached during training
SHAP_START = pd.Timestamp("2014-12-31")
SHAP_END   = pd.Timestamp("2019-01-07")

# Optional: readable feature names for plotting
FEATURE_NAME_MAP = {
    "Feature_0": "IV",
    "Feature_1": "IS",
    "Feature_2": "IK",
    "Feature_3": "Slope",
    # extend if you ever add more features
}

FIG_DIR = PROJECT_ROOT / "src" / "results_fig" / "figures" / "shap_lgbm" / f"{VERSION}_{DATA_VERSION}"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- helpers ----------

def var_code(q: float) -> str:
    """
    Format VaR level as code for filenames, e.g.
    0.025 -> 'Q0025', 0.975 -> 'Q0975'.
    """
    return f"Q{int(q * 10000):04d}"


def load_day_bundle(day_dir: pathlib.Path):
    """
    Loads meta + (standardized) X_train/X_test from a cached day folder.
    Ensures feature order matches training.
    """
    with open(day_dir / "meta.json") as f:
        meta = json.load(f)

    feats = meta["feature_cols"]

    X_train = pd.read_parquet(day_dir / "X_train_std.parquet")
    X_test  = pd.read_parquet(day_dir / "X_test_std.parquet")

    # enforce same feature order used in training
    X_train = X_train[feats]
    X_test  = X_test[feats]

    date_str = meta["date"]
    return feats, X_train, X_test, date_str


def load_booster_for(date_str: str, q_str: str) -> lgb.Booster:
    """
    Loads the LGBM booster saved as:
        trained/lgbm_<VERSION>_<YYYY-MM-DD>_<q>.txt
    where q is formatted with 3 decimals, e.g. '0.025'.
    """
    fname = TRAINED_DIR / f"lgbm_{VERSION}_{date_str}_{q_str}.txt"
    if not fname.exists():
        raise FileNotFoundError(f"Missing model file: {fname}")
    return lgb.Booster(model_file=str(fname))


def shap_for_day_var(day_dir: pathlib.Path, q: float):
    """
    Compute SHAP values for ONE VaR quantile q for one cached test day.
    """
    feats, Xb, Xt, date_str = load_day_bundle(day_dir)

    # background subset (for TreeExplainer; size capped for speed)
    _bg = Xb.sample(min(500, len(Xb)), random_state=42)

    q_str = f"{q:.3f}"  # e.g. 0.025 -> "0.025"
    booster = load_booster_for(date_str, q_str)

    expl = shap.TreeExplainer(
        booster,
        feature_perturbation="tree_path_dependent"
    )
    sv = expl.shap_values(Xt, check_additivity=False)  # (n_rows, n_features)

    return Xt, sv, feats, date_str


# ---------- main ----------

def main():
    print(f"[INFO] PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"[INFO] TRAINED_DIR  = {TRAINED_DIR}")
    print(f"[INFO] EXPLAIN_DIR  = {EXPLAIN_DIR}")
    print(f"[INFO] VERSION      = {VERSION}")
    print(f"[INFO] DATA_VERSION = {DATA_VERSION}")

    # Collect day directories inside date window
    day_dirs_all = sorted([p for p in EXPLAIN_DIR.iterdir() if p.is_dir()])
    day_dirs = []
    for p in day_dirs_all:
        try:
            d = pd.Timestamp(p.name)
        except Exception:
            continue
        if SHAP_START <= d <= SHAP_END:
            day_dirs.append(p)

    if not day_dirs:
        print("[WARN] No saved SHAP bundles found for the requested window.")
        if day_dirs_all:
            print("[HINT] Available cached days:", [p.name for p in day_dirs_all[:5]], "...")
        raise SystemExit(0)

    print(f"[INFO] Using {len(day_dirs)} cached days between {SHAP_START.date()} and {SHAP_END.date()}")

    # Loop over VaR levels (e.g. 2.5% and 97.5%)
    for q in VAR_LEVELS:
        q_pct   = f"{q*100:.1f}%"  # e.g. "2.5%", "97.5%"
        q_code  = var_code(q)

        print(f"\n[INFO] Computing SHAP for VaR level {q:.3f} ({q_pct})")

        X_all = []
        SV_all = []
        feats_ref = None

        for ddir in day_dirs:
            Xt, sv, feats, _date_str = shap_for_day_var(ddir, q)
            if feats_ref is None:
                feats_ref = feats
            X_all.append(Xt.values)    # (n_rows, n_features)
            SV_all.append(sv)          # (n_rows, n_features)

        X_all = np.vstack(X_all)
        SV_all = np.vstack(SV_all)

        # Map to readable feature names for plotting
        feats_ref_readable = [FEATURE_NAME_MAP.get(f, f) for f in feats_ref]

        # ---------- Beeswarm ----------
        plt.figure(figsize=(6, 5))
        shap.summary_plot(
            SV_all,
            features=X_all,
            feature_names=feats_ref_readable,
            show=False,
            plot_type="dot"
        )
        plt.title(f"LightGBM — VaR {q_pct}")
        plt.tight_layout()
        plt.xlabel("SHAP value")
        #plt.show()
        beeswarm_path = FIG_DIR / f"shap_beeswarm_{q_code}_{VERSION}_{DATA_VERSION}.png"
        plt.savefig(beeswarm_path, dpi=200)
        plt.close()

        # ---------- Mean |SHAP| bar chart ----------
        mean_abs = np.abs(SV_all).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]

        plt.figure(figsize=(8, 5))
        plt.bar(range(len(feats_ref_readable)), mean_abs[order])
        plt.xticks(
            range(len(feats_ref_readable)),
            [feats_ref_readable[i] for i in order],
            rotation=0
        )
        plt.ylabel("Mean |SHAP value|")
        plt.title(f"LightGBM — VaR {q_pct}")
        plt.tight_layout()
        bar_path = FIG_DIR / f"shap_bar_{q_code}_{VERSION}_{DATA_VERSION}.png"
        plt.savefig(bar_path, dpi=200)
        plt.close()

        print("Saved:")
        print(" ", beeswarm_path)
        print(" ", bar_path)


if __name__ == "__main__":
    main()
