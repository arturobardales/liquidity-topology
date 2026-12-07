"""Figure data files for the pgfplots figures.

Inputs:  time_filtration.json, netting_need.csv and p_fomc_hourly.csv (intermediate)
Outputs: plots/data/p_time_filt.csv, p_netting_need.csv and p_fomc_hourly.csv
         under the paper directory
Usage:   python 06_figure_data.py

p_time_filt.csv is the typical curve per window D in minutes, with x = log10(D).
p_netting_need.csv holds per window W in seconds the median need_W / gross and the median saving.
p_fomc_hourly.csv is copied as it is.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

# --- Constants ---

# minutes
TIME_FILT_WINDOWS = [5, 15, 30, 60, 120, 240]
TIME_FILT_NETS    = ["rule", "class99all"]
# seconds
NETTING_WINDOWS   = [1, 60, 300, 3600, 14400, 86400]
# year bins (a, b], so 2020-21, 2022-23 and 2024-26
PERIOD_EDGES      = [2019, 2021, 2023, 2026]
PERIOD_LABELS     = ["2020-21", "2022-23", "2024-26"]


# --- Write the data files ---

def write_time_filt(source, target):
    """Write the typical time-filtration curve from the JSON at source to the CSV at target."""
    with open(source) as handle:
        typical = json.load(handle)["typical"]
    columns = [f"{net}_{kind}" for net in TIME_FILT_NETS for kind in ("share", "closed")]

    with open(target, "w") as handle:
        handle.write("D,x," + ",".join(columns) + "\n")

        for window in TIME_FILT_WINDOWS:
            values = [f"{typical[net][str(window)][kind]:.4f}"
                      for net in TIME_FILT_NETS for kind in ("share", "closed")]
            handle.write(f"{window},{np.log10(window):.4f}," + ",".join(values) + "\n")


def write_netting_need(source, target):
    """Write medians of liquidity need per window, network and period to the CSV at target."""
    table = pd.read_csv(source, dtype={"day": str})
    # Assign each day to a period by its year.
    table["period"] = pd.cut(table.day.str[:4].astype(int), PERIOD_EDGES, labels=PERIOD_LABELS)

    # One row per window, with the medians of each network and period.
    rows = []

    for window in NETTING_WINDOWS:
        row = {"x": np.log10(window)}

        for (net, period), group in table.groupby(["network", "period"], observed=True):
            row[f"{net}_{period}_share"] = float(np.median(group[f"need_{window}"] / group.gross))
            row[f"{net}_{period}_save"] = float(np.median(1 - group[f"need_{window}"] / group.need_1))

        rows.append(row)

    pd.DataFrame(rows).to_csv(target, index=False, float_format="%.5f")


# --- Main ---

def main():
    """Write the three figure data files under plots/data."""
    write_time_filt(config.intermediate("time_filtration.json"), config.exhibit("plots/data/p_time_filt.csv"))
    write_netting_need(config.intermediate("netting_need.csv"), config.exhibit("plots/data/p_netting_need.csv"))
    shutil.copyfile(config.intermediate("p_fomc_hourly.csv"), config.exhibit("plots/data/p_fomc_hourly.csv"))


if __name__ == "__main__":
    main()
