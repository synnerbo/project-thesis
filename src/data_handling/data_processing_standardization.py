


# ---- Preflight: check output folder & write permissions ----
PROJECT_ROOT = Path(__file__).resolve().parents[3]   # adjust if needed
OUT_DIR = PROJECT_ROOT / "predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ========== SHAP SNAPSHOTS (ADD) ==========
SNAPSHOT_DIR = PROJECT_ROOT / "src" / "models" / "save_shap"  # <<< CHANGED (your requested path)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
# =========================================================

# We’ll fill SHAP_SNAPSHOT_DATES programmatically (in main)
SHAP_SNAPSHOT_DATES = set()

# Choose which alphas to snapshot (strings, because your alphas are "0.025" etc.)
# Keep a small subset to control cost (you can widen later)
SHAP_SNAPSHOT_ALPHAS = {"0.025", "0.050", "0.950", "0.975"}

WINDOW_SIZE = 2000  

INCLUDE_IV = True
INCLUDE_IS = True
INCLUDE_IK = True
INCLUDE_SLOPE = True

VERSION = "IV" if INCLUDE_IV and not INCLUDE_IS and not INCLUDE_IK and not INCLUDE_SLOPE else \
          "IV_IS" if INCLUDE_IV and INCLUDE_IS and not INCLUDE_IK and not INCLUDE_SLOPE else \
            "IV_IK" if INCLUDE_IV and not INCLUDE_IS and INCLUDE_IK and not INCLUDE_SLOPE else \
                "IV_Slope" if INCLUDE_IV and not INCLUDE_IS and not INCLUDE_IK and INCLUDE_SLOPE else \
                    "IV_IS_IK" if INCLUDE_IV and INCLUDE_IS and INCLUDE_IK and not INCLUDE_SLOPE else \
                        "IV_IS_Slope" if INCLUDE_IV and INCLUDE_IS and not INCLUDE_IK and INCLUDE_SLOPE else \
                            "IV_IK_Slope" if INCLUDE_IV and not INCLUDE_IS and INCLUDE_IK and INCLUDE_SLOPE else \
                                "IV_IS_IK_Slope" if INCLUDE_IV and INCLUDE_IS and INCLUDE_IK and INCLUDE_SLOPE else "None"

print("Model version:", VERSION)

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

# Function to ensure non-crossing quantiles for unified model
def ensure_non_crossing_unified(df: pd.DataFrame) -> pd.DataFrame:
    quantile_cols = [col for col in df.columns if col.startswith('Quantile_')]
    
    def get_alpha(col_name):
        return float(col_name.split('_')[-1])

    quantile_columns_sorted = sorted(quantile_cols, key=get_alpha)

    for idx in df.index:
        for i in range(len(quantile_columns_sorted) - 1):
            col_current = quantile_columns_sorted[i]
            col_next = quantile_columns_sorted[i + 1]
            val_current = df.at[idx, col_current]
            val_next = df.at[idx, col_next]
            # If the current quantile is greater than the next, adjust the next
            if val_current > val_next:
                df.at[idx, col_next] = val_current + 0.0001  # small epsilon to ensure ordering

    return df

# --- SHAP snapshot helper (ADDED) ---
def maybe_snapshot_for_shap(
    model, scaler, X_val_df, feature_cols, test_date_str, alpha_str, version, data_version
):
    """Save model + small scaled background sample + metadata for offline SHAP."""
    if (test_date_str not in SHAP_SNAPSHOT_DATES) or (alpha_str not in SHAP_SNAPSHOT_ALPHAS):
        return

    # 1) Model
    model_path = SNAPSHOT_DIR / f"xgb_{version}_{test_date_str}_{alpha_str}.json"
    model.save_model(str(model_path))

    # 2) Tiny background (already scaled)
    X_bg = X_val_df.sample(n=min(300, len(X_val_df)), random_state=72)
    X_bg_path = SNAPSHOT_DIR / f"Xbg_{version}_{test_date_str}_{alpha_str}.parquet"
    X_bg.to_parquet(X_bg_path, index=False)  # <<< CHANGED (safe write)

    # 3) Meta (feature names; scaler stats for documentation)
    meta = {
        "version": version,
        "data_version": data_version,
        "date": test_date_str,
        "alpha": alpha_str,
        "feature_cols": list(feature_cols),
        "scaler": {
            "mean_": scaler.mean_.tolist(),
            "scale_": scaler.scale_.tolist()
        } if scaler is not None else None
    }
    with open(SNAPSHOT_DIR / f"meta_{version}_{test_date_str}_{alpha_str}.json", "w") as f:
        json.dump(meta, f)
# ------------------------------------


"""
This function combines the preprocessed data into a single DataFrame.
It merges the training, validation, and test sets, ensuring that ONLY THE LAST 'window_size' rows
of the training set are kept to avoid data leakage.
"""

# Function to get a df from the preprocessed data
def combine_processed_data_into_df(window_size=WINDOW_SIZE):
    # loading data, returns object with train, val, test sets
    oil_df = get_oil_df(DATA_VERSION)
    data = get_timeseries_ml_splits(
        df=oil_df, 
        include_iv=INCLUDE_IV, 
        include_is=INCLUDE_IS, 
        include_ik=INCLUDE_IK, 
        include_slope=INCLUDE_SLOPE)

    X_train = data.train.X
    y_train = data.train.y
    X_val = data.validation.X
    y_val = data.validation.y
    X_test = data.test.X
    y_test = data.test.y
    dates_train = data.train.dates
    dates_val = data.validation.dates
    dates_test = data.test.dates

    # make a training set as df 
    feature_cols = [f'Feature_{i}' for i in range(X_train.shape[1])]
    df_train = pd.DataFrame(X_train, columns=feature_cols)
    df_train['Date'] = dates_train
    df_train['Target'] = y_train
    print("Train set shape:", df_train.shape)

    # make a validation set as df, keeping all data
    feature_cols = [f'Feature_{i}' for i in range(X_val.shape[1])]
    df_val = pd.DataFrame(X_val, columns=feature_cols)
    df_val['Date'] = dates_val
    df_val['Target'] = y_val
    print("Validation set shape:", df_val.shape)

    # merge the training and validation sets since we want to predict the test set
    df_train = pd.concat([df_train, df_val], axis=0)
    print("df_train shape after merging with df_val:", df_train.shape)

    # remove all elements from the training set except the last window_size rows
    df_train = df_train.tail(window_size)
    print("df_train shape after keeping only last window_size rows:", df_train.shape)

    print("unique dates in df_train:", df_train['Date'].nunique())
    print("First date in df_train:", df_train['Date'].min())
    print("Last date in df_train:", df_train['Date'].max())

    # do the same for the test set, but keep all data
    feature_cols = [f'Feature_{i}' for i in range(X_test.shape[1])]
    df_test = pd.DataFrame(X_test, columns=feature_cols)
    df_test['Date'] = dates_test
    df_test['Target'] = y_test
    print("Test set shape:", df_test.shape)

    # merge df_train and df_test to get a full dataset
    df_big = pd.concat([df_train, df_test], axis=0)
    print("df_big shape after merging df_train and df_test:", df_big.shape)

    df_big = df_big.sort_values(by='Date').reset_index(drop=True)
    print("df_big shape after sorting by Date:", df_big.shape)

    return df_big, feature_cols  # returns a df with last window_size rows of train + all test

# train and predict XGBoost
def train_and_predict_xgb(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    quantile_alpha,
    label=None,
    return_model=False,): 
    """Train and predict using XGBoost for a specific quantile."""  # <<< CHANGED docstring
    fname = f"trained/xgb_{VERSION}_{label}_{quantile_alpha}.json"
    if label is not None and os.path.exists(fname):
        print(
            f"Model for {label} and quantile {quantile_alpha} already exists. Loading..."
        )
        model = XGBRegressor()
        model.load_model(fname)
        preds = model.predict(X_test)
        if return_model:
            return preds, model
        return preds

    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=float(quantile_alpha),   # <<< CHANGED ensure float
        verbosity=0,
        random_state=72,
        early_stopping_rounds=20,
        enable_categorical=True,  # harmless; features are numeric after scaling
        tree_method="hist",
        n_estimators=204,
        max_depth=2,
        learning_rate=0.19236491653865,
        reg_lambda=12.4950750602713,
        min_child_weight=12.3135806325769,
        subsample=0.941123348742937,
        colsample_bytree=0.993238648561119,
        gamma=3.95103798205749e-05,
        max_bin=192,
        grow_policy="lossguide",
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # save model in case we want to use it later
    # if label:
    #     model.booster_.save_model(fname)
    
    preds = model.predict(X_test)
    if return_model:
        return preds, model
    return preds

# ES quantiles of interest
ES_QUANTILES = [0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99]
p = 5  # 'p' defined as per requirement

# Create a list to store the quantiles (raw floats)
_quantiles_raw = []
for es in ES_QUANTILES:
    if es < 0.5:
        new_quantiles = [es - (es * i / p) for i in range(p)]
    else:
        new_quantiles = [es + ((1 - es) * i / p) for i in range(p)]
    _quantiles_raw.extend(new_quantiles)

# Build (string, float) pairs to avoid type bugs with XGB
quantiles_str = [f"{q:.3f}" for q in _quantiles_raw]           # for column names / dict keys
quantiles_float = [float(q) for q in quantiles_str]            # for the model
QUANTILES = list(zip(quantiles_str, quantiles_float))          # <<< ADDED

def run_quantile_regression_rolling_window(
    df_big: pd.DataFrame,
    feature_cols: list,
    window_size: int = WINDOW_SIZE,
    horizon: int = 1,
    step: int = 1,
    quantiles=QUANTILES,          # <<< CHANGED: use (str,float) pairs
    cat_feature_index=None,):
    """Run quantile regression with rolling window approach."""

    # Gather the sorted unique dates
    unique_dates = df_big['Date'].sort_values().unique()

    # Prepare a list to store predictions
    predictions_list = []

    # Iterate over the unique dates with the specified step
    for i in tqdm(range(window_size, len(unique_dates) - horizon + 1, step), desc="Rolling Window Progress"):
        # Training window covers the unique dates from (i - window_size) to i 
        train_strart_index = i - window_size  # inclusive
        train_end_index = i                   # exclusive
        train_dates_range = unique_dates[train_strart_index:train_end_index]

        # The test date is unique_dates[i + horizon - 1]
        test_date_index = i + horizon - 1
        if test_date_index >= len(unique_dates):
            break
        test_date_val = unique_dates[test_date_index]
        test_date_str = pd.Timestamp(test_date_val).strftime("%Y-%m-%d")

        # Build train/val subsets
        df_window = df_big[df_big['Date'].isin(train_dates_range)].copy()
        if len(df_window) < 2:
            continue

        df_window.sort_values(by='Date', inplace=True)
        split_index = int(len(df_window) * 0.8)
        df_train = df_window.iloc[:split_index]
        df_val = df_window.iloc[split_index:]

        # Build test subset: all rows whose date is the test_date_val
        df_test = df_big[df_big['Date'] == test_date_val].copy()
        if df_test.empty:
            continue

        # Extract features and target
        X_train = df_train[feature_cols]
        y_train = df_train['Target'].values
        X_val = df_val[feature_cols]
        y_val = df_val['Target'].values
        X_test = df_test[feature_cols]
        y_test = df_test['Target'].values
        test_dates = df_test['Date'].values

        # --- Standardize per rolling window (no leakage) ---
        scaler = StandardScaler()
        scaler.fit(X_train)  # fit only on training window
        X_train = pd.DataFrame(scaler.transform(X_train), columns=feature_cols)
        X_val   = pd.DataFrame(scaler.transform(X_val), columns=feature_cols)
        X_test  = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

        # (optional) sanity checks
        # assert list(X_train.columns) == feature_cols
        # assert not pd.isna(X_train).any().any()

        # For each quantile alpha, train a model, predict on test 
        pred_quantiles = {}
        for alpha_str, alpha_val in tqdm(quantiles, desc="Quantiles Progress"):
            try:
                preds, fitted_model = train_and_predict_xgb(
                    X_train, y_train, X_val, y_val, X_test,
                    quantile_alpha=alpha_val,         # float to model
                    label=test_date_str,
                    return_model=True,
                )
                pred_quantiles[alpha_str] = preds   # keep string key for column naming

                # snapshot if this date/alpha is selected (inside loop)
                maybe_snapshot_for_shap(
                    model=fitted_model,
                    scaler=scaler,                            # per-window StandardScaler
                    X_val_df=X_val,                           # already scaled
                    feature_cols=feature_cols,
                    test_date_str=test_date_str,
                    alpha_str=alpha_str,
                    version=VERSION,
                    data_version=DATA_VERSION,
                )

            except Exception as e:
                print(f"[WARN] Predict failed date={test_date_str} alpha={alpha_str}: {e}")
                pred_quantiles[alpha_str] = None  # so we can write NaNs later and not crash

        # Store predictions with corresponding test dates, for each row in test set
        for row_index in range(len(df_test)):
            row_dict = {
                'Date': test_dates[row_index],
                'TrueY': y_test[row_index],
            }
            for alpha_str, _ in quantiles:
                arr = pred_quantiles.get(alpha_str)
                row_dict[f'Quantile_{alpha_str}'] = (
                    arr[row_index] if arr is not None else float('nan')
                )
            predictions_list.append(row_dict)

    # Build final df with all predictions
    df_predictions = pd.DataFrame(predictions_list)
    # Reorder columns
    quantile_cols = [c for c in df_predictions.columns if c.startswith('Quantile_')]
    final_cols = ['Date', 'TrueY'] + sorted(quantile_cols)
    df_predictions = df_predictions[final_cols].sort_values(by='Date').reset_index(drop=True)
    return df_predictions

def main_global_rolling_preds():
    df_big, feature_cols = combine_processed_data_into_df(window_size=WINDOW_SIZE)
    print("DF_big shape:", df_big.shape)

    # ========= SELECT LAST-MONTH DATES (ADDED) =========
    # We want all test dates between 2018-12-01 and 2019-01-07 inclusive
    start = pd.Timestamp("2018-12-01")
    end   = pd.Timestamp("2019-01-07")
    all_dates = df_big['Date'].sort_values().unique()
    last_month = [d for d in all_dates if (pd.Timestamp(d) >= start) and (pd.Timestamp(d) <= end)]
    SHAP_SNAPSHOT_DATES.clear()
    SHAP_SNAPSHOT_DATES.update([pd.Timestamp(d).strftime("%Y-%m-%d") for d in last_month])
    print(f"Selected {len(SHAP_SNAPSHOT_DATES)} snapshot dates in [2018-12-01, 2019-01-07].")
    # ===================================================

    df_predictions = run_quantile_regression_rolling_window(
        df_big=df_big,  
        feature_cols=feature_cols,
        window_size=WINDOW_SIZE,
        horizon=1,
        step=1,
        quantiles=QUANTILES,   # <<< CHANGED: pass pairs
    )
    print("Prediction shape:")
    print(df_predictions.shape)

    # Ensure non-crossing quantiles
    df_no_crossing = ensure_non_crossing_unified(df_predictions)
    print("Prediction shape after ensuring non-crossing quantiles:")
    print(df_no_crossing.shape)
    return df_no_crossing

# Estimating ES from quantiles
def estimate_es_from_predictions(
    df_predictions: pd.DataFrame,
    es_alpha_list: list =ES_QUANTILES,
    p: int =5,) -> pd.DataFrame:

    df_out = df_predictions.copy()

    for es_alpha in es_alpha_list:
        if es_alpha < 0.5:
            alpha_subs = [es_alpha - (es_alpha * i / p) for i in range(p)]
        else:
            alpha_subs = [es_alpha + ((1 - es_alpha) * i / p) for i in range(p)] 

        # Format to 3 decimal places for matching column names
        alpha_subs_3dec = [f"{q:.3f}" for q in alpha_subs]

        # List of column names corresponding to these alphas
        sub_quantile_cols = [f'Quantile_{q}' for q in alpha_subs_3dec]

        # Check which of these columns exist in df_out
        existing_cols = [col for col in sub_quantile_cols if col in df_out.columns]
        if not existing_cols:
            print(f"WARNING: No columns found for ES alpha {es_alpha}. Skipping.")
            continue

        df_out[f'ES_{es_alpha:.3f}'] = df_out[existing_cols].mean(axis=1)

    return df_out


final_df = main_global_rolling_preds()
predictions_copy = final_df.copy()
es_df = estimate_es_from_predictions(final_df, es_alpha_list=ES_QUANTILES, p=5)

outfile = OUT_DIR / f"XGB_STANDARDIZED_{VERSION}.csv"
es_df.to_csv(outfile, index=False)
print(f"Saved predictions to {outfile}")
