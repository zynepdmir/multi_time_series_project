"""Printing and saving: every table goes to the console and to outputs/tables/*.csv,
every figure to outputs/figures/*.pdf (vector format, for the report)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import TABLE_DIR, FIG_DIR, STATE_FILE  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "figure.dpi": 110, "savefig.bbox": "tight"})


def show_table(df, name, title, digits=4):
    """Print a table and save it as outputs/tables/<name>.csv."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(df)
    df.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.max_rows", 500):
        print(f"\n==== {title}  [tables/{name}.csv] ====")
        print(df.round(digits).to_string(index=False))
    return df


def save_fig(fig, name):
    """Save a figure as outputs/figures/<name>.pdf (vector)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  figure saved: figures/{name}.pdf")


def load_state():
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(**kw):
    s = load_state(); s.update(kw)
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(s, indent=2, default=str))


def need_state(key, script):
    s = load_state()
    if key not in s:
        raise SystemExit(f"'{key}' not found: run {script} first (or run_all.py).")
    return s[key]
