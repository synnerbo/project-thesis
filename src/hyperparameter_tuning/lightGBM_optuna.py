# %%

# Add shared path and import
import os
import sys
import json
import optuna
import pandas as pd
import numpy as np
import subprocess
from lightgbm import LGBMRegressor, early_stopping
from pyparsing import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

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

# %%
# =============================================================================
# 2. Quantile setup
# =============================================================================
CONFIDENCE_LEVELS = [0.90, 0.95, 0.98]
lower_quantiles = [np.round((1 - cl) / 2, 5) for cl in CONFIDENCE_LEVELS]
upper_quantiles = [1 - lq for lq in lower_quantiles]
n_es_quantiles = 5
es_quantiles = [
    np.round(small_q, 5)
    for q in lower_quantiles
    for small_q in np.linspace(0, q, n_es_quantiles + 1)[1:]
]
all_quantiles = [
    float(n) for n in sorted(set(lower_quantiles + upper_quantiles + es_quantiles))
]

print(f"Quantiles: {all_quantiles}")


# =============================================================================
# 3. Define Quantile Loss
# =============================================================================
def quantile_loss(y_true, y_pred, alpha):
    residual = y_true - y_pred
    return np.maximum(alpha * residual, (alpha - 1) * residual).mean()


# =============================================================================
# 4. Optuna Objective
# =============================================================================
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 100.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "subsample": trial.suggest_float("subsample", 0.3, 1.0),
        "subsample_freq": trial.suggest_int("subsample_freq", 0, 10),
        "max_bin": trial.suggest_int("max_bin", 128, 512),
        "cat_l2": trial.suggest_float("cat_l2", 1e-4, 100.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 5.0),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "extra_trees": trial.suggest_categorical("extra_trees", [True, False]),
        "random_state": 72,
        "boosting_type": "gbdt",
        "objective": "quantile",
        "verbose": -1,
    }

    print(f"Trial {trial.number}: {json.dumps(params, indent=2)}")

    quantile_losses = {}

    for alpha in all_quantiles:
        print(f"Training for quantile: {alpha:.5f}")
        model = LGBMRegressor(**params, alpha=alpha)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds = model.predict(X_val)
        loss = quantile_loss(y_val, preds, alpha)
        quantile_losses[alpha] = loss

    for alpha, loss in quantile_losses.items():
        trial.set_user_attr(f"QL_{alpha:.3f}", loss)

    avg_loss = np.mean(list(quantile_losses.values()))    
    # Take some breaks because LightGBM is so much faster than the others
    import time

    time.sleep(60)
    
    return avg_loss


# =============================================================================
# 5. Git Commit Callback
# =============================================================================
"""
def git_commit_callback(study: optuna.Study, trial: optuna.Trial):
    print(f"Trial {trial.number} finished. Committing to Git.")
    try:
        subprocess.run(["git", "pull", "--no-edit"], check=True)
        subprocess.run(["git", "add", "optuna"], check=True)
        commit_header = f"LGB tuning trial {trial.number} - Updated study DB"
        commit_body = (
            f"Trial {trial.number} finished with objective value: {trial.value}\n"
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
# 6. Run Optuna Study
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

study.optimize(objective, n_trials=n_trials) #callbacks=[git_commit_callback])

# %%
