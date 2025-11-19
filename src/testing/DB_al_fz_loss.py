import pandas as pd
import numpy as np
 
# ===============================
#   FZ0 and AL Loss Functions
# ===============================
def fz_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates the FZ loss, as specified by Patton et al. (2019).
    """
    L = (returns < VaR).astype(int)
    term1 = -L * (VaR - returns) / (quantile * ES)
    term2 = VaR / ES
    term3 = np.log(-ES)
    return term1 + term2 + term3 - 1
 
 
def al_loss(returns: np.ndarray, VaR: np.ndarray, ES: np.ndarray, quantile: float):
    """
    Calculates the Asymmetric Laplace Density log score (Taylor, 2017).
    """
    L = (returns < VaR).astype(int)
    term1 = -np.log((quantile - 1) / ES)
    term2 = -(returns - VaR) * (quantile - L) / (quantile * ES)
    return term1 + term2
 
 
# ===============================
#   Load Data
# ===============================
df = pd.read_csv("src/predictions/DB_STANDARDIZED_fixIV_IS_IK_Slope.csv")
 
# Use percentage returns from cleaned data
returns = df["LogReturn"]
 
# Quantile levels to evaluate
alphas = [0.010, 0.025, 0.050, 0.165, 0.835, 0.950, 0.975, 0.990]
results = []
 
 
# ===============================
#   Compute Losses
# ===============================
for alpha in alphas:
    q_col = f"DB_{alpha:.3f}".rstrip("0").rstrip(".")
    es_col = f"DB_ES_{alpha:.3f}".rstrip("0").rstrip(".")
 
    if q_col not in df.columns or es_col not in df.columns:
        print(f"⚠️ Missing columns for α={alpha}")
        continue
 
    VaR = df[q_col].copy()
    ES = df[es_col].copy()
    r = returns.copy()
 
    # Flip for upper tails
    if alpha > 0.5:
        r = -r
        VaR = -VaR
        ES = -ES
        alpha = 1 - alpha  # mirror quantile
 
    # Compute losses
    fz_vals = fz_loss(r, VaR, ES, quantile=alpha)
    al_vals = al_loss(r, VaR, ES, quantile=alpha)
 
    print(
        f"α={alpha:.3f} | FZ mean={fz_vals.mean():.4f}, std={fz_vals.std():.4f} | "
        f"AL mean={al_vals.mean():.4f}, std={al_vals.std():.4f}"
    )
 
    results.append({
        "alpha": alpha,
        "FZ_mean": fz_vals.mean(),
        "AL_mean": al_vals.mean()
    })
 
# --- Summary table ---
results_df = pd.DataFrame(results)
print("\n=== FZ and AL Loss Summary ===")
print(results_df.round(3))
 
 

 

 