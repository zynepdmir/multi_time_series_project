"""Single entry point: runs the whole analysis in order and writes every table
(outputs/tables/*.csv), figure (outputs/figures/*.pdf) and the full console log
(outputs/run_log.txt). Usage:  python run_all.py   (about 2-5 minutes on a laptop CPU)

To run one step only, run its script, e.g.  python scripts/s04_vecm.py
(each step reads the decisions of the earlier steps from outputs/state.json)."""
import os
import platform
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["s01_data_exploration.py", "s02_unit_roots.py", "s03_cointegration.py", "s04_vecm.py",
         "s05_var_infl.py", "s06_causality.py", "s07_svar.py", "s08_ml_setup.py",
         "s09_forecast_evaluation.py"]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    state = out / "state.json"
    if state.exists():
        state.unlink()                         # start from a clean state
    log = open(out / "run_log.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(f"Python {platform.python_version()} on {platform.platform()}; CPU: {platform.processor() or platform.machine()}; "
          f"{os.cpu_count()} logical cores")
    times = []
    t_all = time.perf_counter()
    for s in STEPS:
        print("\n" + "#" * 80 + f"\n# {s}\n" + "#" * 80)
        t0 = time.perf_counter()
        runpy.run_path(str(ROOT / "scripts" / s), run_name="__main__")
        times.append((s, time.perf_counter() - t0))
        print(f"\n[{s} finished in {times[-1][1]:.1f} s]")
    import pandas as pd
    pd.DataFrame(times, columns=["script", "seconds"]).to_csv(out / "tables" / "t00_runtime.csv", index=False)
    print(f"\nAll steps finished in {(time.perf_counter() - t_all) / 60:.1f} minutes.")
    log.close(); sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
