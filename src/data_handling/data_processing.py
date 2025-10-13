from dataclasses import dataclass
from functools import cached_property

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]  # go up to repo root
BRENT_PATH = ROOT / "data" / "BRENT.csv"
WTI_PATH   = ROOT / "data" / "WTI.csv"


LOOKBACK_DAYS = 30
TRAIN_VALIDATION_SPLIT = "2013-12-31"
VALIDATION_TEST_SPLIT = "2014-12-31"

@dataclass
class DataColumnsSplit:
    X: np.ndarray                 # [n_samples, lookback, n_features]
    col_names: list[str]           # Column names for the X matrix
    y: np.ndarray                 # [n_samples] 
    dates: List[pd.Timestamp]     # one date per sample (aligned with y)

    @cached_property
    def df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Date": self.dates,
                **{f: self.X[:, i] for i, f in enumerate(self.col_names)},
                "LogReturn": self.y,
            }
        ).set_index("Date")


@dataclass
class TrainValTestData:
    train: DataColumnsSplit
    validation: DataColumnsSplit
    test: DataColumnsSplit



def load_and_clean(path, price_col):
    """
    Load and clean Brent/WTI data.
    
    Args:
        path (str): Path to the CSV file.
        price_col (str): Column name for the price ("Brent_Price" or "WTI_Price").
    
    Returns:
        pd.DataFrame: Cleaned dataframe with columns:
            Date, Price, IV, IS, IK, Slope, LogReturn
            (IV, IS, IK, Slope shifted to align with next-day return)
    """
    # Load CSV and drop empty rows
    df = pd.read_csv(path).dropna(how="all")

    # Rename price column to standard name
    df = df.rename(columns={price_col: "Price"})

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

    # Convert Price to numeric and forward-fill missing values
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").ffill()

    # Round IV, IS, IK to 4 decimals
    cols_to_round = ["IV", "IS", "IK"]
    df[cols_to_round] = df[cols_to_round].round(4)

    # Take log of IV (make sure no zero/negative values)
    # df["IV"] = np.log(df["IV"]+1e-12)


    # Compute log returns
    df["LogReturn_unshifted"] = np.log(df["Price"] / df["Price"].shift(1))

    # === Align target with next-day return ===
    # The model will use today's features to predict next day's return
    df["LogReturn"] = df["LogReturn_unshifted"].shift(-1)

    # Shift forward-looking features by 1 day
    features = ["IV", "IS", "IK", "Slope"]
    # df[features] = df[features].shift(1)

    # Drop rows where features or LogReturn are NaN
    df = df.dropna(subset=features + ["LogReturn"]).reset_index(drop=True)

    return df



from typing import List, Optional, Tuple

# TODO: implement when we need sequences for LSTM
def _make_sequences(df: pd.DataFrame,
                    feature_cols: List[str],
                    lookback: int
                    ) -> Tuple[np.ndarray, np.ndarray, list[pd.Timestamp]]:
    return np.array([]), np.array([]), []


def get_timeseries_ml_splits(
        df: pd.DataFrame,
        include_iv: bool =True, 
        include_is: bool =True, 
        include_ik: bool =False, 
        include_slope: bool =False,
        feature_cols: Optional[List[str]] = None,
        lookback: Optional[int] = None,   # None or 1 -> flat (2D). >1 -> sequences (3D) later.
) -> TrainValTestData:
    """
    General data prep for ML models.
    - Input df must have: 'Date', 'LogReturn', and feature columns (e.g., IV, IS, IK, Slope)
    - Chronological split by TRAIN_VALIDATION_SPLIT and VALIDATION_TEST_SPLIT
    - Returns TrainValTestData with:
        * flat 2D X if lookback in [None, 1] (for LightGBM/XGB/etc.)
        * 3D sequences if lookback > 1 (for LSTM later)
    """
    assert df is not None, "Pass a cleaned DataFrame (e.g., brent or wti)."

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

     # Resolve feature columns
    if feature_cols is None:
        wanted = []
        if include_iv:    wanted.append("IV")
        if include_is:    wanted.append("IS")
        if include_ik:    wanted.append("IK")
        if include_slope: wanted.append("Slope")
        # keep only those present in df
        feature_cols = [c for c in wanted if c in df.columns]
    # Final guard
    if not feature_cols:
        raise ValueError("No feature columns selected/found. "
                         "Enable flags (include_iv/is/ik/slope) or pass feature_cols=[...].")

    # Drop rows with missing inputs/target
    df = df.dropna(subset=["LogReturn"] + feature_cols)

    # Build X, y, dates
    if lookback is None or lookback == 1:
        # Flat 2D (LightGBM-ready)
        X_all = df[feature_cols].to_numpy(dtype=np.float32)
        y_all = df["LogReturn"].to_numpy(dtype=np.float32)
        d_all = pd.to_datetime(df["Date"]).tolist()
    else:
        # 3D sequences for LSTM (future-proof)
        X_all, y_all, d_all = _make_sequences(df, feature_cols, lookback) # TODO implement this function if LSTM

    # Chronological split by the LABEL date
    d_series = pd.to_datetime(d_all)
    t_cut = pd.to_datetime(TRAIN_VALIDATION_SPLIT)
    v_cut = pd.to_datetime(VALIDATION_TEST_SPLIT)

    train_mask = d_series < t_cut
    val_mask   = (d_series >= t_cut) & (d_series < v_cut)
    test_mask  = d_series >= v_cut

    def pack(mask) -> DataColumnsSplit:
        idx = np.where(mask)[0]
        return DataColumnsSplit(
            X=X_all[idx],
            col_names=feature_cols,
            y=y_all[idx],
            dates=[d_series[i] for i in idx],
        )

    return TrainValTestData(
        train=pack(train_mask),
        validation=pack(val_mask),
        test=pack(test_mask),
    )


# Function to check and print a quick summary of the splits 
def quick_split_check(data, n=3):
    def show(name, part):
        dates = list(map(pd.to_datetime, part.dates))
        n_samples = len(dates)
        d0 = dates[0].date() if n_samples else "—"
        d1 = dates[-1].date() if n_samples else "—"
        print(f"\n[{name}] samples={n_samples}  range={d0} → {d1}")
        if n_samples:
            # build a tiny preview with Date + first few feature columns + y
            preview = pd.DataFrame(part.X[:n, :min(part.X.shape[1], 5)],
                       columns=part.col_names[:min(part.X.shape[1], 5)])
            preview["Date"] = [d.date() for d in dates[:n]]
            preview["y"] = part.y[:n]
            print(preview)
    show("Train", data.train)
    show("Validation", data.validation)
    show("Test", data.test)

# Example usage
wti = load_and_clean(WTI_PATH, price_col="WTI_Price")
data = get_timeseries_ml_splits(df=wti)  # flat 2D by default
quick_split_check(data)

print(wti.tail())
print(wti.head())


# Read the WTI.csv file
wti_path = "data/WTI.csv"
wti = pd.read_csv(wti_path)

# Check column names to confirm
print("Columns:", wti.columns.tolist())

# Define the price column
price_col = "WTI_Price"


# Ensure Date is datetime type and sorted chronologically
wti["Date"] = pd.to_datetime(wti["Date"], dayfirst=True)
wti = wti.sort_values("Date").reset_index(drop=True)

# Now count rows strictly after the validation/test split
rows_after_split = wti[wti["Date"] > VALIDATION_TEST_SPLIT].shape[0]
print(f"Number of rows after {VALIDATION_TEST_SPLIT}: {rows_after_split}")

# Optional: sanity check the first and last few dates
print("First 5 dates:\n", wti["Date"].head())
print("Last 5 dates:\n", wti["Date"].tail())


