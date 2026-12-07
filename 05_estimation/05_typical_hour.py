"""Typical weekday afternoon hour, as medians over weekday hours 12:00 to 16:00 New York.

Inputs:  hourly_circ.csv, hourly_ph.csv and hourly_conv.csv (intermediate)
Outputs: typical_hour.json keyed by network (rule, class99all) with circ_share, relay_share,
         absorb_share, b1, b1_robust, surv10k, retained, gross_m_2024 and circ_m_2024
Usage:   python 05_typical_hour.py

The sample is weekdays from 2021, New York hours 12, 13, 14 and 15.
gross_m_2024 and circ_m_2024 are medians in $ million for 2024 on.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

# --- Constants ---

NETS = ("rule", "class99all")


# --- Load ---

def load_afternoons(name, columns):
    """Read the given columns of a table and keep weekday afternoon hours from 2021."""
    table = pd.read_csv(config.intermediate(name), usecols=["network", "bin_start"] + columns)
    local = pd.to_datetime(table.bin_start, unit="s", utc=True).dt.tz_convert("America/New_York")
    keep  = (local.dt.weekday < 5) & (local.dt.hour.between(12, 15)) & (local.dt.year >= 2021)
    return table[keep]


# --- Compute ---

def medians_of_net(circ, ph, conv):
    """Return the typical-hour medians of one network as floats."""
    # The 2024 medians use hours from 2024 on.
    year = pd.to_datetime(circ.bin_start, unit="s", utc=True).dt.year
    late = circ[year >= 2024]

    out  = dict(circ_share=circ.circ_share.median(), relay_share=circ.relay_share.median(),
                absorb_share=circ.absorb_share.median(),
                b1=ph.b1.median(), b1_robust=ph.b1_robust.median(), surv10k=ph.surv10k.median(),
                retained     = conv.retained.median(),
                gross_m_2024 = late.gross.median() / 1e6, circ_m_2024=late.circ.median() / 1e6)

    return {key: float(value) for key, value in out.items()}


# --- Main ---

def main():
    """Compute the medians for both networks and write typical_hour.json."""
    # Load the afternoon hours of each table.
    circ = load_afternoons("hourly_circ.csv", ["gross", "eta", "circ"])
    ph   = load_afternoons("hourly_ph.csv", ["b1", "b1_robust", "circ", "circ_q4"])
    conv = load_afternoons("hourly_conv.csv", ["retained"])

    # Derived outcomes: shares of gross, and the survival of circulation above $10k.
    circ = circ.assign(circ_share=circ.circ / circ.gross, relay_share=circ.eta - circ.circ / circ.gross,
                       absorb_share=1 - circ.eta)
    ph   = ph.assign(surv10k=ph.circ_q4 / ph.circ)

    # Medians by network, written and printed.
    out = {net: medians_of_net(circ[circ.network == net], ph[ph.network == net],
                               conv[conv.network == net]) for net in NETS}
    with open(config.output("typical_hour.json"), "w") as handle:
        json.dump(out, handle, indent=1)
    print(pd.DataFrame(out).round(3))


if __name__ == "__main__":
    main()
