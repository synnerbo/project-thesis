import os
from pathlib import Path
import sys
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from catboost import CatBoostRegressor

SRC_DIR = Path(__file__).resolve().parents[3]  # -> .../src
sys.path.insert(0, str(SRC_DIR))
from data_handling.data_processing import WTI_PATH, BRENT_PATH, get_timeseries_ml_splits, load_and_clean


# ---- Preflight: check output folder & write permissions ----
PROJECT_ROOT = Path(__file__).resolve().parents[3]   # adjust if needed
OUT_DIR = PROJECT_ROOT / "predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 2000  

INCLUDE_IV = True
INCLUDE_IS = True
INCLUDE_IK = True
INCLUDE_SLOPE = False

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

    # changing shape to not take in lags as features
    #X_train = X_train[:, -1, :]
    #X_val = X_val[:, -1, :]
    #X_test = X_test[:, -1, :]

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

    # merge the training and validation sets since we want to predict  the test set
    df_train = pd.concat([df_train, df_val], axis=0)
    print("df_train shape after merging with df_val:", df_train.shape)

    # remove all elements from the training set except the last window_size rows
    df_train = df_train.tail(window_size)
    print("df_train shape after keeping only last window_size rows:", df_train.shape)

    print("unique dates in df_train:", df_train['Date'].nunique())

    # print first and last date in df_train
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

    return df_big, feature_cols # returns a df with the last window_size rows of the training set and all rows of the test set

# train and predict catboost
def train_and_predict_catboost(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    quantile_alpha,
    cat_features_indices: list[int],
    label=None,):
    """Train and predict using catboost for a specific quantile."""
    fname = f'trained/catboost_{VERSION}_{label}_{quantile_alpha}.cbm' 

    if os.path.exists(fname):
        print(f'Model {fname} already exists. Loading model...')
        model = CatBoostRegressor()
        model.load_model(fname, format="cbm")
        return model.predict(X_test)

    model = CatBoostRegressor(
        loss_function=f"Quantile:alpha={quantile_alpha}",
        iterations=560,
        learning_rate= 0.0922029456675788,
        depth= 5,
        l2_leaf_reg= 5.73656005251542,
        random_strength= 0.636043322151607,
        bagging_temperature= 0.700676583723189,
        border_count= 128,
        leaf_estimation_iterations= 1,
        subsample=0.714409836491603,
        random_seed = 72,
        early_stopping_rounds = 50,
        verbose = False,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        cat_features=cat_features_indices,
    )
    preds = model.predict(X_test)

    if label:
        try:
            os.mkdir("trained")
        except FileExistsError:
            pass
        model.save_model(
            fname,
            format="cbm",
        )

    return preds

# ES quantiles of interest
ES_QUANTILES = [0.01, 0.025, 0.05, 0.165, 0.835, 0.95, 0.975, 0.99]
p = 5  # 'p' defined as per requirement

# Create a list to store the quantiles
quantiles = []

for es in ES_QUANTILES:
    # For ES values less than 0.5, we calculate and append in descending order
    if es < 0.5:
        new_quantiles = [es - (es * i / p) for i in range(p)]
    # For ES values greater than or equal to 0.5, we calculate and append in ascending order
    else:
        new_quantiles = [es + ((1 - es) * i / p) for i in range(p)]
    quantiles.extend(new_quantiles)

# Format to 3 decimal places
quantiles = [f"{q:.3f}" for q in quantiles]



def run_quantile_regression_rolling_window(
    df_big: pd.DataFrame,
    feature_cols: list,
    window_size: int = WINDOW_SIZE,
    horizon: int = 1,
    step: int = 1,
    quantiles=quantiles,
    cat_feature_index=None,):
    """Run quantile regression with rolling window approach."""

    # Gather the sorted unique dates
    unique_dates = df_big['Date'].sort_values().unique()

    # Prepare a list to store predictions
    predictions_list = []

    # Iterate over the unique dates with the specified step
    for i in tqdm(range(window_size, len(unique_dates) - horizon + 1, step), desc="Rolling Window Progress"):
        # Training window covers the unique dates from (i - window_size) to i 
        train_strart_index = i - window_size #inclusive
        train_end_index = i #exclusive
        train_dates_range = unique_dates[train_strart_index:train_end_index]

        # The test date is unique_dates[i + horizon - 1]
        test_date_index = i + horizon - 1 # -1 because the last index in training is exclusive
        if test_date_index >= len(unique_dates):
            break # stop when we are out of bounds
        test_date_val = unique_dates[test_date_index]

        # Build train/val subsets: all rows whose date is in train_dates_range 
        df_window = df_big[df_big['Date'].isin(train_dates_range)].copy()
        if len(df_window) < 2: # if less than 2 rows, skip
            continue 

        # Sort window by date and split into train/val (80/20 split)
        df_window.sort_values(by='Date', inplace=True)
        split_index = int(len(df_window) * 0.8)
        df_train = df_window.iloc[:split_index] 
        df_val = df_window.iloc[split_index:]

        # Build test subset: all rows whose date is the test_date_val
        df_test = df_big[df_big['Date'] == test_date_val].copy()
        if df_test.empty: # if no rows, skip. Possibly because no data for that date
            continue

        # Extract features and target
        X_train = df_train[feature_cols]
        y_train = df_train['Target'].values
        X_val = df_val[feature_cols]
        y_val = df_val['Target'].values
        X_test = df_test[feature_cols]
        y_test = df_test['Target'].values # not used for training, just for evaluation
        test_dates = df_test['Date'].values

        # --- NEW: Standardize per rolling window (no leakage) ---
        scaler = StandardScaler()
        scaler.fit(X_train)                   # fit only on training window
        X_train = pd.DataFrame(scaler.transform(X_train), columns=feature_cols)
        X_val   = pd.DataFrame(scaler.transform(X_val), columns=feature_cols)
        X_test  = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

        # For each quantile alpha, train a model, predict on test 
        pred_quantiles = {}
        for alpha in tqdm(quantiles, desc="Quantiles Progress"):
            y_pred = train_and_predict_catboost(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                quantile_alpha=alpha,
                cat_features_indices=cat_feature_index,
                label=test_date_val.strftime("%Y-%m-%d"),
            )
            pred_quantiles[alpha] = y_pred

        # Store predictions with corresponding test dates, for each row in test set
        for row_index in range(len(df_test)):
            row_dict = {
                'Date': test_dates[row_index],
                'TrueY': y_test[row_index],
            }

            for alpha in quantiles:
                row_dict[f'Quantile_{alpha}'] = pred_quantiles[alpha][row_index]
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

    df_predictions = run_quantile_regression_rolling_window(
        df_big=df_big,  
        feature_cols=feature_cols,
        window_size=WINDOW_SIZE,
        horizon=1,
        step=1,
        quantiles=quantiles,
        cat_feature_index=None, # assuming no categorical features for now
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
        alpha_subs = []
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

outfile = OUT_DIR / f"catboost_predictions_{VERSION}_full_{DATA_VERSION}_{WINDOW_SIZE}ws.csv"
es_df.to_csv(outfile, index=False)
print(f"Saved predictions to {outfile}")