"""Settings shared by every script (one place to change them)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "dataset_combined.xlsx"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
STATE_FILE = OUT_DIR / "state.json"      # decisions passed from one script to the next

SEED = 563                # every random draw in the project starts from this seed

# Model settings
SEASON = 12               # 11 centred seasonal dummies + constant in every VAR / VECM
K_MAX = 6                 # largest levels-VAR lag order considered for the VECM
P_MAX = 8                 # largest lag order in the VAR_infl lag search (Part 5)
DMAX = 1                  # Toda-Yamamoto: extra lag (the inflation rates are at most I(1))
IRF_H = 24                # impulse-response horizon of VAR_infl / SVAR (months)
IRF_H_VECM = 36           # impulse-response horizon of the VECM (months)
N_BOOT = 1000             # bootstrap replications for impulse-response bands
N_WILD = 999              # wild-bootstrap replications for Granger tests
OUTLIER_MONTHS = ["2020-06", "2020-07", "2021-12", "2023-07"]   # robustness dummies
Z_IRF_ORDER = ["d_lCOST", "RATE", "lSALES", "d_lKFE"]           # Cholesky order (VECM)

# Break-robust unit-root tests
BREAK_TRIM = 0.15         # no break in the first / last 15% of the sample
N_SIM_BREAK = 500         # Monte Carlo draws for critical values and power

# Forecast comparison
EVAL_START = "2022-01"    # first month forecast (first origin 2021-12)
HORIZONS = [1, 3, 6, 12]
P_MAX_FC = 6              # max lag searched inside each forecasting window
FC_IC = "aic"             # criterion of the inner loop
KMAX_FC = 4               # max levels-VAR lag order of the VECM inside the loop
QUANTS = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
N_BOOT_FC = 500           # bootstrap paths per forecast (VAR-type intervals)
SUBPERIODS = {"2021-12..2023-05 surge": ("2021-12", "2023-05"),
              "2023-06..2024-12 disinflation": ("2023-06", "2024-12"),
              "2025-01..2026-08 recent": ("2025-01", "2026-08")}

# LightGBM (tuned on 2015-2021 only) and Chronos-2 (zero-shot)
LGB_GRID = [dict(num_leaves=nl, min_data_in_leaf=md, nrounds=nr)
            for nr in (25, 50, 150) for md in (5, 10, 20) for nl in (3, 7)]
USE_CHRONOS = True        # False skips the foundation model
CHRONOS_MODEL = "amazon/chronos-2"
CHRONOS_REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"   # Hugging Face commit tested
