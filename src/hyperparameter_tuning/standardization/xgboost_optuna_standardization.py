# %%
import json
import os
import time

# Change to the directory where the script is located
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Change to Code folder so that imports and paths work correctly
os.chdir("../..")

import optuna
import pandas as pd
import numpy as np
import subprocess
from xgboost import XGBRegressor
import sys
from pyparsing import Path
# TOP OF FILE
from pathlib import Path
import sys

# ---------- Project paths ----------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from data_handling.data_processing_standardization import (
    BRENT_PATH,
    WTI_PATH,
    get_timeseries_ml_splits,
    load_and_clean,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "optuna"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FEATURE COMBO HANDLING
# =============================================================================

FEATURE_COMBOS = {
    "IV": {
        "INCLUDE_IV": True,
        "INCLUDE_IS": False,
        "INCLUDE_IK": False,
        "INCLUDE_SLOPE": False,
    },
    "IV_IS": {
        "INCLUDE_IV": True,
        "INCLUDE_IS": True,
        "INCLUDE_IK": False,
        "INCLUDE_SLOPE": False,
    },
    "IV_IK": {
        "INCLUDE_IV": True,
        "INCLUDE_IS": False,
        "INCLUDE_IK": True,
        "INCLUDE_SLOPE": False,
    },
    "IV_Slope": {
        "INCLUDE_IV": True,
        "INCLUDE_IS": False,
        "INCLUDE_IK": False,
        "INCLUDE_SLOPE": True,
    },
    "IV_IS_IK_Slope": {
        "INCLUDE_IV": True,
        "INCLUDE_IS": True,
        "INCLUDE_IK": True,
        "INCLUDE_SLOPE": True,
    },
}

# argv[1] = n_trials, argv[2] = feature_combo
try:
    n_trials = int(sys.argv[1])
except (IndexError, ValueError):
    n_trials = 100

try:
    feature_combo = sys.argv[2]
except IndexError:
    feature_combo = "IV"  # default

if feature_combo not in FEATURE_COMBOS:
    raise ValueError(
        f"Unknown feature_combo '{feature_combo}'. "
        f"Valid options: {list(FEATURE_COMBOS.keys())}"
    )

flags = FEATURE_COMBOS[feature_combo]
INCLUDE_IV    = flags["INCLUDE_IV"]
INCLUDE_IS    = flags["INCLUDE_IS"]
INCLUDE_IK    = flags["INCLUDE_IK"]
INCLUDE_SLOPE = flags["INCLUDE_SLOPE"]

WTI_DATA = True
BRENT_DATA = False

DATA_VERSION = (
    "wti"
    if WTI_DATA and not BRENT_DATA
    else "brent"
    if BRENT_DATA and not WTI_DATA
    else "None"
)

print("Data version:", DATA_VERSION)
print(f"Running XGBoost Optuna with feature combo: {feature_combo}")
print(f"Flags: {flags}")

# =============================================================================
# 1. Load Data
# =============================================================================

def get_oil_df(data_version):
    if data_version == "wti":
        return load_and_clean(WTI_PATH, price_col="WTI_Price")
    elif data_version == "brent":
        return load_and_clean(BRENT_PATH, price_col="Brent_Price")
    else:
        raise ValueError("Invalid data version. Choose 'wti' or 'brent'.")


print("Loading data...")
oil_df = get_oil_df(DATA_VERSION)
data = get_timeseries_ml_splits(
    df=oil_df,
    include_iv=INCLUDE_IV,
    include_is=INCLUDE_IS,
    include_ik=INCLUDE_IK,
    include_slope=INCLUDE_SLOPE,
)

X_train = data.train.X
y_train = data.train.y
X_val   = data.validation.X
y_val   = data.validation.y

feature_cols = list(data.train.df.columns.drop("LogReturn"))

X_train = pd.DataFrame(X_train, columns=feature_cols)
X_val   = pd.DataFrame(X_val,   columns=feature_cols)

# Ensure float types
X_train = X_train.astype("float64")
X_val   = X_val.astype("float64")

print("Data loaded.")
print("Features:", feature_cols)

# %%
# =============================================================================
# 2. Quantile setup
# =============================================================================
CONFIDENCE_LEVELS = [0.90, 0.95, 0.98]
lower_quantiles = [float(np.round((1 - cl) / 2, 5)) for cl in CONFIDENCE_LEVELS]
upper_quantiles = [float(np.round(1 - lq, 5)) for lq in lower_quantiles]
n_es_quantiles = 5
lower_es_quantiles = [
    float(np.round(small_q, 5))
    for q in lower_quantiles
    for small_q in np.linspace(0.0, q, n_es_quantiles + 1)[1:]
]
upper_es_quantiles = [float(np.round(1.0 - q, 5)) for q in lower_es_quantiles]

all_quantiles = sorted(
    set(lower_quantiles + upper_quantiles + lower_es_quantiles + upper_es_quantiles)
)
print(f"Quantiles used for tuning ({len(all_quantiles)}): {all_quantiles}")

# %%
# =============================================================================
# 3. Define Quantile Loss
# =============================================================================
def quantile_loss(y_true, y_pred, alpha):
    residual = y_true - y_pred
    return np.maximum(alpha * residual, (alpha - 1) * residual).mean()

# %%
# =============================================================================
# 4. Define Optuna Objective
# =============================================================================
def objective(trial):
    params = {
        "early_stopping_rounds": 20,
        "tree_method": "hist",
        "enable_categorical": True,
        "random_state": 72,
        "n_estimators": trial.suggest_int("n_estimators", 100, 350),
        "max_depth": trial.suggest_int("max_depth", 2, 4),
        "learning_rate": trial.suggest_float("learning_rate", 0.1, 0.25, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1, 50, log=True),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 3, 300.0, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        "max_bin": trial.suggest_int("max_bin", 80, 256),
        "grow_policy": trial.suggest_categorical(
            "grow_policy", ["depthwise", "lossguide"]
        ),
    }

    print(f"Hyperparameters: {json.dumps(params, indent=2)}")

    quantile_losses = {}

    for alpha in all_quantiles:
        print(f"Training for quantile: {alpha:.5f}")

        model = XGBRegressor(
            **params,
            objective="reg:quantileerror",
            quantile_alpha=alpha,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        preds = model.predict(X_val)
        loss = quantile_loss(y_val, preds, alpha)
        quantile_losses[alpha] = loss

    for alpha, loss in quantile_losses.items():
        trial.set_user_attr(f"QL_{alpha:.3f}", float(loss))

    time.sleep(60)  # slow it down to match others a bit

    avg_loss = np.mean(list(quantile_losses.values()))
    return avg_loss

# %%
# =============================================================================
# 5. Run Optuna Study with SQLite Storage
# =============================================================================
storage_url = f"sqlite:///{(OUT_DIR / 'optuna.db').as_posix()}"

study = optuna.create_study(
    direction="minimize",
    study_name=f"xgb_standardization_{feature_combo}",
    storage=storage_url,
    load_if_exists=True,
)

study.optimize(objective, n_trials=n_trials)

print("Best parameters:")
print(study.best_params)


