# %%

# Add shared path and import
import os
import sys
import json
import optuna
import pandas as pd
import numpy as np
from pyparsing import Path
from catboost import CatBoostRegressor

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
INCLUDE_SLOPE = False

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


# =============================================================================
# 2. Define Quantile Loss
# =============================================================================
def quantile_loss(y_true, y_pred, alpha):
    residual = y_true - y_pred
    return np.maximum(alpha * residual, (alpha - 1) * residual).mean()


# =============================================================================
# 3. Define Optuna Objective
# =============================================================================
def objective(trial):
    params = {
        "iterations": trial.suggest_int("iterations", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
        "depth": trial.suggest_int("depth", 2, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.5, 3.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.5, 2.0),
        "border_count": trial.suggest_int("border_count", 128, 256),
        "leaf_estimation_iterations": trial.suggest_int(
            "leaf_estimation_iterations", 1, 5
        ),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "random_seed": 72,
        "early_stopping_rounds": 30,
        "verbose": False,
    }
 
 
    print(f"Parameters: {json.dumps(params, indent=2)}")

    quantile_losses = {}

    for alpha in all_quantiles:
        print(f"Training for quantile: {alpha:.5f}")

        model = CatBoostRegressor(
            **params,
            loss_function=f"Quantile:alpha={alpha}",
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
        )

        preds = model.predict(X_val)
        loss = quantile_loss(y_val, preds, alpha)
        quantile_losses[alpha] = loss

    for alpha, loss in quantile_losses.items():
        trial.set_user_attr(f"QL_{alpha:.5f}", loss)

    avg_loss = np.mean(list(quantile_losses.values()))
    return avg_loss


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
        commit_header = f"Trial {trial.number} - Updated study DB"
        commit_body = (
            f"Catboost tuning trial {trial.number} finished with objective value: {trial.value}\n"
            f"Hyperparameters: {trial.params}\n"
        )
        for key, val in trial.user_attrs.items():
            commit_body += f"{key}: {val}\n"
        subprocess.run(
            ["git", "commit", "-m", commit_header, "-m", commit_body], check=True
        )
        subprocess.run(["git", "push"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Git commit failed: {e}")
"""

# =============================================================================
# 5. Run Optuna Study
# =============================================================================


storage_url = f"sqlite:///{(OUT_DIR / 'optuna.db').as_posix()}"
study = optuna.create_study(
    direction="minimize",
    study_name="lgb_tuning",
    storage=storage_url,
    load_if_exists=True,
)
try:
    n_trials = int(sys.argv[1])
except:
    n_trials = 100

study.optimize(objective, n_trials=n_trials)

# =============================================================================
# 6. Save Results
# =============================================================================
print("Best parameters:")
print(study.best_params)

best_params_df = pd.DataFrame([study.best_params])
best_params_df.to_csv("CatBoost_WTI_ES_hyperparams.csv", index=False)

print("Done.")