"""Step 8 - Learning-based model and foundation model (report Section IV).

(a) LightGBM, trained by us: one model per horizon (direct strategy), target = the
    common target, the cumulative h-month log change of the KFE (x100). Boosting starts
    from the baseline h x (last 3-month average inflation). Hyperparameters tuned ONCE,
    by an inner rolling validation on 2015-2021 only (before the first forecast origin).
(b) Chronos-2 (amazon/chronos-2, pinned revision), pretrained, used zero-shot on house-
    price inflation, with and without the other three series as covariates.

Outputs
  tables: t08_lgb_tuning
  state:  LGB_CFG, LGB_TUNE_SECS, CHRONOS_LOAD_SECS
Runtime: about 15 seconds; the first run also downloads Chronos-2 (about 0.5 GB).
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from stat563.config import LGB_GRID, EVAL_START, USE_CHRONOS, CHRONOS_MODEL, CHRONOS_REVISION
from stat563.data import load_all
from stat563 import forecasting as fc
from stat563.output import show_table, save_state

Y, LV, Z, X = load_all()
LV_init = LV.loc[:str(pd.Period(EVAL_START, "M") - 1)]
print(f"Tuning LightGBM on {LV_init.index[0]} to {LV_init.index[-1]} (about 1 minute) ...")
t0 = time.perf_counter()
tune = fc.tune_lgb(LV_init, LGB_GRID)
secs = time.perf_counter() - t0
tune = show_table(tune.sort_values("rel_RMSE"), "t08_lgb_tuning",
                  "LightGBM tuning grid (rel_RMSE < 1 = better than the 3-month-average baseline)", 3)
cfg = tune.iloc[0][["num_leaves", "min_data_in_leaf", "nrounds"]].astype(int).to_dict()
if tune.rel_RMSE.min() >= 1:
    print("Note: no configuration beat the 3-month-average baseline in the inner validation;\n"
          "the forecast comparison reports the baseline itself as the model 'MA3'.")
print("Chosen LightGBM settings:", cfg, "(learning rate 0.03), tuning took", round(secs, 1), "s")

load_secs = None
if USE_CHRONOS:
    t0 = time.perf_counter()
    try:
        fc.chronos_setup(CHRONOS_MODEL, CHRONOS_REVISION)
        load_secs = time.perf_counter() - t0
        out = fc.fc_chronos(LV_init, 3)
        print(f"Chronos-2 loaded in {load_secs:.1f} s. Test forecast of log KFE from {LV_init.index[-1]}:",
              np.round(out["point"], 4))
    except Exception as e:                                       # noqa: BLE001
        print("Chronos-2 could not be loaded:", e, "\nSet USE_CHRONOS = False in stat563/config.py.")
save_state(LGB_CFG=cfg, LGB_TUNE_SECS=secs, CHRONOS_LOAD_SECS=load_secs)
