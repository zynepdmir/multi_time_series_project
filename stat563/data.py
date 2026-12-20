"""Data loading and the transformations used by the models."""
import numpy as np
import pandas as pd

from .config import DATA_FILE

VAR_INFO = pd.DataFrame({
    "variable": ["KFE", "RATE", "SALES", "COST"],
    "column": ["V1", "V2", "V3", "V4"],
    "code": ["TP.KFE.TR", "TP.KTF12", "TP.AKONUTSAT2.KTRTOPLAM", "T2"],
    "description": ["Residential property price index (hedonic)",
                    "Interest rate on new (flow) TL housing loans",
                    "Mortgaged house sales, Turkiye total",
                    "Construction cost index"],
    "unit": ["index, 2023 = 100", "% per year, monthly mean of weekly data",
             "number of dwellings", "index, 2015 = 100"],
    "source": ["CBRT (EVDS)", "Banks, via CBRT (EVDS)", "TurkStat, via CBRT (EVDS)",
               "TurkStat (table T2)"],
    "in_VECM": ["d_lKFE: monthly inflation", "RATE: level", "lSALES: log level",
                "d_lCOST: monthly inflation"],
    "in_VAR_infl": ["d_lKFE: monthly inflation", "d_RATE: 1st difference",
                    "d_lSALES: 1st difference of log", "d_lCOST: monthly inflation"]})

LABELS = {"KFE": "House price index (KFE, 2023=100)",
          "RATE": "Interest rate on new TL housing loans (%)",
          "SALES": "Mortgaged house sales (dwellings)",
          "COST": "Construction cost index (2015=100)"}


def load_raw(path=DATA_FILE):
    """The four series with a monthly PeriodIndex."""
    raw = pd.read_excel(path)
    idx = pd.PeriodIndex(pd.to_datetime(raw.iloc[:, 0].astype(str)), freq="M")
    Y = pd.DataFrame(raw.iloc[:, 1:5].to_numpy(float), index=idx,
                     columns=["KFE", "RATE", "SALES", "COST"])
    if Y.isna().any().any():
        raise ValueError("The data contain missing values - check the Excel file.")
    return Y


def make_levels(Y):
    return pd.DataFrame({"lKFE": np.log(Y["KFE"]), "RATE": Y["RATE"],
                         "lSALES": np.log(Y["SALES"]), "lCOST": np.log(Y["COST"])})


def make_i1_block(LV):
    """Z: the system of the VECM (Plan A): two inflation rates, the rate, log sales."""
    return pd.DataFrame({"d_lKFE": LV["lKFE"].diff(), "RATE": LV["RATE"],
                         "lSALES": LV["lSALES"], "d_lCOST": LV["lCOST"].diff()}).dropna()


def make_var_infl(LV, sales_levels=False):
    """X: VAR_infl (Plan B), the VAR in the inflation rates themselves: cost inflation,
    change in the loan rate, change in log sales, house-price inflation. Not
    differenced again (that would over-difference). sales_levels=True keeps log sales
    in levels (sensitivity check)."""
    X = pd.DataFrame({"d_lCOST": LV["lCOST"].diff(), "d_RATE": LV["RATE"].diff(),
                      "d_lSALES": LV["lSALES"].diff(), "d_lKFE": LV["lKFE"].diff()})
    if sales_levels:
        X = X.rename(columns={"d_lSALES": "lSALES"})
        X["lSALES"] = LV["lSALES"]
    return X.dropna()


def make_dZ(LV):
    """First differences of Z (VAR_dinfl: the VECM with alpha = 0)."""
    dZ = make_i1_block(LV).diff().dropna()
    dZ.columns = ["dd_lKFE", "d_RATE", "d_lSALES", "dd_lCOST"]
    return dZ


Z2X = {"d_lKFE": "dd_lKFE", "RATE": "d_RATE", "lSALES": "d_lSALES", "d_lCOST": "dd_lCOST"}


def months(df):
    """Calendar month (1..12) of every row."""
    return np.asarray(df.index.month)


def ym(df):
    return [str(p) for p in df.index]


def impulse_dummies(df, months_list):
    lab = ym(df)
    return pd.DataFrame({"d" + m.replace("-", "_"): [1.0 if l == m else 0.0 for l in lab]
                         for m in months_list}, index=df.index)


def load_all():
    Y = load_raw()
    LV = make_levels(Y)
    return Y, LV, make_i1_block(LV), make_var_infl(LV)
