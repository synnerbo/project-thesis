# %%
import json
import os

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

REPO_ROOT = Path(__file__).resolve().parents[2]   # .../tio4550-project-thesis
SRC_DIR    = REPO_ROOT / "src"                    # .../tio4550-project-thesis/src
sys.path.insert(0, str(SRC_DIR))

from data_handling.data_processing import BRENT_PATH, WTI_PATH, get_timeseries_ml_splits, load_and_clean

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "optuna"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# =============================================================================
# 1. Load Data
# =============================================================================
INCLUDE_IV = True
INCLUDE_IS = False
INCLUDE_IK = False
INCLUDE_SLOPE = True

WTI_DATA = True
BRENT_DATA = False 

DATA_VERSION = "wti" if WTI_DATA and not BRENT_DATA else \
                "brent" if BRENT_DATA and not WTI_DATA else "None"

print("Data version:", DATA_VERSION)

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
    include_slope=INCLUDE_SLOPE)

X_train = data.train.X #[:, -1, :]
y_train = data.train.y
X_val = data.validation.X #[:, -1, :]
y_val = data.validation.y


feature_cols = list(data.train.df.columns.drop("LogReturn")) 

X_train = pd.DataFrame(X_train, columns=feature_cols)
X_val = pd.DataFrame(X_val, columns=feature_cols)

# Set correct types
# Make sure everything is float
X_train = X_train.astype("float64")
X_val = X_val.astype("float64")


print("Data loaded.")

# %%
# Define the confidence levels and quantiles of interest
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
# 2. Define Quantile Loss
# =============================================================================
def quantile_loss(y_true, y_pred, alpha):
    residual = y_true - y_pred
    return np.maximum(alpha * residual, (alpha - 1) * residual).mean()


# %%
# =============================================================================
# 3. Define Optuna Objective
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

    # Store each quantile loss as a user attribute
    for alpha, loss in quantile_losses.items():
        trial.set_user_attr(f"QL_{alpha:.3f}", float(loss))

    import time

    time.sleep(60)

    avg_loss = np.mean(list(quantile_losses.values()))
    return avg_loss


# %%
# =============================================================================
# 4. Git Commit Callback
# =============================================================================
"""
def git_commit_callback(study: optuna.Study, trial: optuna.Trial):
    print(
        f"Trial {trial.number} finished with value: {trial.value}. Committing DB to git."
    )
    try:
        subprocess.run(["git", "pull", "--no-edit"], check=True)
        subprocess.run(["git", "add", "optuna"], check=True)
        commit_header = f"XGB tuning trial {trial.number} - Updated study DB"
        commit_body = (
            f"Trial {trial.number} finished with objective value: {trial.value}\n"
            f"Hyperparameters: {trial.params}\n"
        )

        # Include per-quantile losses
        for key, val in trial.user_attrs.items():
            commit_body += f"{key}: {val}\n"

        subprocess.run(
            ["git", "commit", "-m", commit_header, "-m", commit_body], check=True
        )
        subprocess.run(["git", "push"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Git commit failed: {e}")
"""

# %%
# =============================================================================
# 5. Run Optuna Study with SQLite Storage
# =============================================================================
storage_url = f"sqlite:///{(OUT_DIR / 'optuna.db').as_posix()}"
study = optuna.create_study(
    direction="minimize",
    study_name="xgb_tuning_IV_Slope_smallIntervals",
    storage=storage_url,
    load_if_exists=True,
)
try:
    n_trials = int(sys.argv[1])
except:
    n_trials = 100
study.optimize(objective, n_trials=n_trials)  # callbacks=[git_commit_callback])

# %%
