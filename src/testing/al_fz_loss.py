import pandas as pd
import numpy as np

def fz_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates the FZ loss, as specified by Patton et al. (2019).
 
    Args:
        returns: Array of returns.
        VaR: Value at Risk estimates for the quantile level (negative number = loss).
        ES: Expected Shortfall estimates for the quantile level (negative number = loss).
        quantile: Quantile level (lower quantile => bigger loss). **NB**: Not confidence level.
    """
    L = (returns < VaR).astype(int)
    term1 = -L * (VaR - returns) / (quantile * ES)
    term2 = VaR / ES
    term3 = np.log(-ES)
    return term1 + term2 + term3 - 1

def al_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates Assymetric Laplace Density log score, as introduced by Taylor (2017).
 
    Args:
        returns: Array of returns.
        VaR: Value at Risk estimates for the quantile level (negative number = loss).
        ES: Expected Shortfall estimates for the quantile level (negative number = loss).
        quantile: Quantile level. **NB**: Not confidence level.
    """
    L = (returns < VaR).astype(int)
    term1 = -np.log((quantile - 1) / ES)
    term2 = -(returns - VaR) * (quantile - L) / (quantile * ES)
    return term1 + term2


# Load your model prediction CSV
df = pd.read_csv("src/predictions/catboost_predictions_IV_IS_IK_full_wti_2000ws_tunedHyperpar_trial125.csv")

# --- Quantile levels to evaluate ---
alphas = [0.010, 0.025, 0.050, 0.950, 0.975, 0.990]
returns = df["TrueY"]

results = []

# --- Loop through all α levels ---
for alpha in alphas:
    q_col = f"Quantile_{alpha:.3f}"
    es_col = f"ES_{alpha:.3f}"
    if q_col not in df.columns or es_col not in df.columns:
        print(f"Missing columns for alpha={alpha}")
        continue

    VaR = df[q_col].copy()
    ES = df[es_col].copy()
    r = returns.copy()

    # --- Flip for upper tails ---
    if alpha > 0.5:
        r = -r
        VaR = -VaR
        ES = -ES
        alpha = 1 - alpha  # use mirrored quantile

    fz_mean = fz_loss(r, VaR, ES, quantile=alpha).mean()
    al_mean = al_loss(r, VaR, ES, quantile=alpha).mean()

    results.append({
        "alpha": alpha,
        "FZ_mean": fz_mean,
        "AL_mean": al_mean
    })

# --- Summary table ---
results_df = pd.DataFrame(results)
print("\n=== FZ and AL Loss Summary ===")
print(results_df.round(3))