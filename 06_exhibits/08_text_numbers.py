"""Numbers quoted in the text of the paper, recomputed from saved intermediates.

Inputs:  intermediates from stages 01 to 05, named in the source column of the output
Outputs: text_numbers.csv under the paper directory, columns key, value, paper_text, source, match
Usage:   python 08_text_numbers.py

value is the recomputed number and text is that number written the way the paper writes it.
match is yes when the text equals paper_text, the string quoted in the paper.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck

# --- Constants ---

FIRST_DAY  = "2020-01-01"  # sample of the activity totals
LAST_DAY   = "2026-07-18"
BANDWIDTHS = [2, 4, 6]     # robustness bandwidths in the footnote, the main one is 3
NETS       = ["rule", "class99all"]
WEEKDAYS   = 5             # weekdays by hours of the main window give the weekday-by-hour cells
HOURS      = 6
COLUMNS    = ["key", "value", "paper_text", "source", "match"]


# --- Text formats, one per way the paper writes a number ---

def billion(x):
    """Write x as billions with two decimals."""
    return f"{x / 1e9:.2f} billion"


def trillion(x):
    """Write x as trillions with two decimals."""
    return f"{x / 1e12:.2f} trillion"


def million(x):
    """Write x as millions with one decimal."""
    return f"{x / 1e6:.1f} million"


def percent(x, digits=1):
    """Write the fraction x as a percentage number without the sign."""
    return f"{100 * x:.{digits}f}"


def count(x):
    """Write the integer x with thousands separators."""
    return f"{int(round(x)):,}"


def fixed(x, digits=2):
    """Write x with the given number of decimals."""
    return f"{x:.{digits}f}"


def pvalue(p):
    """Write a p-value with two decimals, or three below 0.01."""
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


# --- Load and summarise intermediates ---

def load_json(rel):
    """Read an intermediate JSON file."""
    with open(config.intermediate(rel)) as handle:
        return json.load(handle)


def activity_totals():
    """Return days, transfers and value summed over the daily activity files.

    DuckDB adds floats in thread order, so the last digits of the value vary between runs.
    The value is rounded to whole dollars to make the output deterministic.
    """
    pattern                = str(config.intermediate("metrics/activity") / "*.parquet")
    days, transfers, value = duck.connect(preserve_insertion_order=True).execute(
        "SELECT count(*), sum(payments), sum(value_usd) FROM read_parquet(?) "
        "WHERE day BETWEEN ? AND ?", [pattern, FIRST_DAY, LAST_DAY]).fetchone()
    return days, transfers, float(round(value))


def largest_component():
    """Return the size of the largest owner group of the classifier map."""
    owner = np.memmap(config.intermediate("cpp/user_c99all.bin"), np.uint32, "r")
    return int(np.bincount(owner).max())


def netting_savings():
    """Return medians of netting results for 2024-2026 per network."""
    table = pd.read_csv(config.intermediate("netting_need.csv"), dtype={"day": str})
    # Medians over the days of 2024 to 2026.
    table  = table[(table.day >= "2024") & (table.day < "2027")]
    result = {}

    for net in NETS:
        group       = table[table.network == net]

        result[net] = {
            "need_share": float(np.median(group.need_1 / group.gross)),
            "need_value": float(np.median(group.need_1)),
            "hour":       float(np.median(1 - group.need_3600 / group.need_1)),
            "four_hours": float(np.median(1 - group.need_14400 / group.need_1)),
            "day":        float(np.median(1 - group.need_86400 / group.need_1)),
            "day_value":  float(np.median(group.need_1 - group.need_86400)),
        }

    return result


# --- Rows of the output ---

def bandwidth_rows(hourly):
    """Return the rows of the bandwidth footnote from hourly_rd.json."""
    source = "hourly_rd.json (05_estimation/01_hourly_rd.py)"

    def cell(net, outcome, bandwidth):
        return hourly[net][outcome][f"rate_only|{bandwidth}"]

    # Circulating share and log circulation of the rule network at each bandwidth.
    rows   = []
    shares = [cell("rule", "circ_share", bw) for bw in BANDWIDTHS]
    for bw, entry, paper_text in zip(BANDWIDTHS, shares, ["3.0", "2.6", "2.7"]):
        rows.append((f"bw_rule_circ_share_{bw}", entry["stat"], percent(entry["stat"]), paper_text, source))
    rows.append(("bw_rule_circ_share_pmax", max(e["p"] for e in shares),
                 pvalue(max(e["p"] for e in shares)), "0.03", source))
    circ = [cell("rule", "log_circ", bw) for bw in BANDWIDTHS]
    rows.append(("bw_rule_log_circ_min", min(e["stat"] for e in circ),
                 fixed(min(e["stat"] for e in circ)), "0.36", source))
    rows.append(("bw_rule_log_circ_max", max(e["stat"] for e in circ),
                 fixed(max(e["stat"] for e in circ)), "0.44", source))
    rows.append(("bw_rule_log_circ_pmax", max(e["p"] for e in circ),
                 pvalue(max(e["p"] for e in circ)), "0.007", source))

    # Log value of both owner networks, with the numbers quoted in the paper.
    quoted = {"rule": (["0.08", "0.16", "0.17"], ["0.45", "0.04", "0.02"]),
              "class99all": (["0.12", "0.17", "0.18"], ["0.25", "0.04", "0.009"])}

    for net, (stats, pvalues) in quoted.items():
        for bw, paper_stat, paper_p in zip(BANDWIDTHS, stats, pvalues):
            entry = cell(net, "log_value", bw)
            rows.append((f"bw_{net}_log_value_{bw}", entry["stat"], fixed(entry["stat"]), paper_stat, source))
            rows.append((f"bw_{net}_log_value_p_{bw}", entry["p"], pvalue(entry["p"]), paper_p, source))

    return rows


def build_rows():
    """Return the list of (key, value, text, paper_text, source) rows."""
    # Load every input once.
    days, transfers, value = activity_totals()
    edge_files             = len(list(config.intermediate("cpp/edges").glob("*.bin")))
    shares                 = load_json("within_owner_shares.json")
    cv                     = load_json("cpp/cv_cpp.json")["catboost"]
    hourly                 = load_json("hourly_rd.json")
    five_minute            = load_json("five_minute_sample.json")
    hourly_circ = pd.read_csv(config.intermediate("hourly_circ.csv"), usecols=["lp_failed"])
    typical = load_json("time_filtration.json")["typical"]
    hour    = load_json("typical_hour.json")
    saving  = netting_savings()

    # Source labels for the output column.
    activity       = "metrics/activity/*.parquet (01_extract/03_daily_activity.py)"
    shares_source  = "within_owner_shares.json (03_owners_classifier/06_within_owner_shares.py)"
    netting_source = "netting_need.csv (04_network_measures/08_netting_need.py)"
    typical_source = "time_filtration.json (05_estimation/06_time_filtration_typical.py)"

    # Data totals, ownership shares and classifier AUCs.
    rows = [
        ("days", days, count(days), "2,391", activity),
        ("edge_files", edge_files, count(edge_files), "2,391", "cpp/edges/*.bin (02_owners_rule/02_encode_edges_cpp.sh)"),
        ("transfers", transfers, billion(transfers), "3.41 billion", activity),
        ("value", value, trillion(value), "26.99 trillion", activity),
        ("within_rule_transfers", shares["rule"]["transfers"], percent(shares["rule"]["transfers"]), "13.5", shares_source),
        ("within_rule_value", shares["rule"]["value"], percent(shares["rule"]["value"]), "10.0", shares_source),
        ("within_class_transfers", shares["class99all"]["transfers"], percent(shares["class99all"]["transfers"]), "23.4", shares_source),
        ("within_class_value", shares["class99all"]["value"], percent(shares["class99all"]["value"]), "64.5", shares_source),
        ("auc_cv", cv["auc"], fixed(cv["auc"]), "0.92", "cpp/cv_cpp.json (03_owners_classifier/04_classifier_train.py)"),
        ("auc_ofac", cv["ofac_auc"], fixed(cv["ofac_auc"]), "0.86", "cpp/cv_cpp.json (03_owners_classifier/04_classifier_train.py)"),
    ]

    size = largest_component()
    rows.append(("largest_component", size, million(size), "10.4 million",
                 "cpp/user_c99all.bin (03_owners_classifier/05_classifier_score_cluster_cpp.sh)"))

    # Bandwidth footnote, then the hourly sample sizes.
    rows += bandwidth_rows(hourly)
    hourly_source = "hourly_rd.json (05_estimation/01_hourly_rd.py)"
    obs           = int((hourly_circ.lp_failed == 0).sum())
    rows += [
        ("hourly_obs", obs, count(obs), "83,574", "hourly_circ.csv (04_network_measures/03_hourly_circulation.py)"),
        ("pool_days", hourly["rule"]["n_pool"], count(hourly["rule"]["n_pool"]), "1,357", hourly_source),
        ("obs_per_group", hourly["rule"]["circ_share"]["rate_only|3"]["n_obs"],
         count(round(hourly["rule"]["circ_share"]["rate_only|3"]["n_obs"], -2)), "8,400", hourly_source),
        ("wh_cells", WEEKDAYS * HOURS, count(WEEKDAYS * HOURS), "30", "5 weekdays by 6 hours of the main window"),
    ]

    # Five-minute sample size.
    five_source = "five_minute_sample.json (04_network_measures/09_five_minute_sample.py)"
    rows += [
        ("five_min_obs", five_minute["n_obs"], count(five_minute["n_obs"]), "686,086", five_source),
        ("five_min_days", five_minute["n_days"], count(five_minute["n_days"]), "2,385", five_source),
    ]

    # Typical hour, then the netting savings.
    hour_source = "typical_hour.json (05_estimation/05_typical_hour.py)"
    rows += [
        ("nettable_share_rule", hour["rule"]["circ_share"], percent(hour["rule"]["circ_share"], 0), "6", hour_source),
        ("nettable_share_class", hour["class99all"]["circ_share"], percent(hour["class99all"]["circ_share"], 0), "52", hour_source),
        ("circ_million_rule", hour["rule"]["circ_m_2024"], count(hour["rule"]["circ_m_2024"]), "34", hour_source),
        ("circ_million_class", hour["class99all"]["circ_m_2024"], count(hour["class99all"]["circ_m_2024"]), "105", hour_source),
    ]
    rule, cls = saving["rule"], saving["class99all"]
    rows += [
        ("hourly_saving_rule", rule["hour"], percent(rule["hour"]), "3.6", netting_source),
        ("hourly_saving_class", cls["hour"], percent(cls["hour"]), "2.9", netting_source),
        ("daily_saving_rule", rule["day"], percent(rule["day"], 0), "28", netting_source),
        ("daily_saving_class", cls["day"], percent(cls["day"], 0), "18", netting_source),
        ("four_hour_saving_rule", rule["four_hours"], percent(rule["four_hours"]), "9.5", netting_source),
        ("need_share_rule", rule["need_share"], percent(rule["need_share"], 0), "24", netting_source),
        ("need_share_class", cls["need_share"], percent(cls["need_share"], 0), "13", netting_source),
        ("need_per_day_rule", rule["need_value"], f"{rule['need_value'] / 1e9:.1f} billion", "4.2 billion", netting_source),
        ("daily_saving_value_rule", rule["day_value"], f"{rule['day_value'] / 1e9:.1f} billion", "1.2 billion", netting_source),
        ("daily_saving_value_class", cls["day_value"], f"{round(cls['day_value'] / 1e6, -1):.0f} million", "130 million", netting_source),
    ]

    # Closed share of the time filtration at 15 minutes and 2 hours.
    for net, label in (("rule", "rule"), ("class99all", "class")):
        for window, name in (("15", "15min"), ("120", "2h")):
            closed     = typical[net][window]["closed"]
            paper_text = {("rule", "15"): "0.9", ("class99all", "15"): "3.6",
                          ("rule", "120"): "40", ("class99all", "120"): "55"}[(net, window)]
            rows.append((f"time_filt_{name}_{label}", closed, percent(closed, 1 if window == "15" else 0), paper_text, typical_source))

    return rows


# --- Main ---

def main():
    """Write text_numbers.csv with one row per quoted number."""
    with open(config.exhibit("text_numbers.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)

        for key, value, text, paper_text, source in build_rows():
            writer.writerow([key, repr(float(value)) if isinstance(value, float) else value,
                             paper_text, source, "yes" if text == paper_text else "no"])
            print(f"{key}: {text} (paper {paper_text})")


if __name__ == "__main__":
    main()
