import subprocess
import sys
from pathlib import Path

# Base directory = the folder where this script lives
BASE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("lgb",      BASE_DIR / "lightGBM_optuna_standardization.py"),
    ("catboost", BASE_DIR / "catboost_optuna_standardization.py"),
    ("xgb",      BASE_DIR / "xgboost_optuna_standardization.py"),
]

FEATURE_COMBOS = [
    "IV",
    "IV_IS",
    "IV_IK",
    "IV_Slope",
    "IV_IS_IK_Slope",
]

N_TRIALS = 100  # change if you want more/less trials per combo


def main():
    python_exe = sys.executable  # use current venv's Python

    for model_name, script_path in SCRIPTS:
        for combo in FEATURE_COMBOS:
            print("=" * 80)
            print(f"Running {model_name} with feature combo {combo}")
            print(f"Script: {script_path}")
            print("=" * 80)

            subprocess.run(
                [
                    python_exe,
                    str(script_path),
                    str(N_TRIALS),
                    combo,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
