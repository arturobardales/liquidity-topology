"""Compare the pipeline results on the synthetic data with the planted structure.

Inputs:  <root>/data/example_truth.json (make_synthetic.py), and under <root>/data/daily
         owner_map.parquet, hourly_rd.json, cpp/cv_cpp.json and cpp/user_c99all.bin
Outputs: <root>/summary.json and a short printed summary
Usage:   python summarize.py <root> [--seconds S]

The RD rows are the bandwidth-3 cells of hourly_rd.json, the main specification of the paper.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import fomc_calendar


# --- Constants ---

NETS      = ("wallet", "rule", "class99all")
GROUPS    = ("rate_only", "minutes")
BANDWIDTH = 3  # hours on each side of 14:00
OUTCOME   = "circ_share"


# --- Compare ---

def rule_owners(owner_map, truth):
    """Return the counts of planted collectors and deposits recovered by the deposit rule."""
    found      = dict(zip(owner_map.column("addr").to_pylist(), owner_map.column("owner").to_pylist()))
    deposits   = truth["deposits"]
    collectors = set(truth["collectors"])
    correct    = sum(1 for d, c in deposits.items() if found.get(d) == c)
    wrong      = sum(1 for d, c in deposits.items() if d in found and found[d] != c)

    return {
        "collectors_planted": len(collectors),
        "collectors_found":   len(collectors & set(found.values())),
        "deposits_planted":   len(deposits),
        "deposits_correct":   correct,
        "deposits_wrong":     wrong,
        "other_mapped":       sum(1 for a in found if a not in deposits),
    }


def rd_cells(hourly_rd):
    """Return rd[net][group] -> stat, p, se of the circulating-share jump at the main bandwidth."""
    return {net: {group: {key: hourly_rd[net][OUTCOME][f"{group}|{BANDWIDTH}"][key]
                          for key in ("stat", "p", "se", "n")}
                  for group in GROUPS}
            for net in NETS}


def classifier(cv, owners):
    """Return the classifier AUCs and the size of its owner network."""
    return {"auc": cv["catboost"]["auc"], "ofac_auc": cv["catboost"]["ofac_auc"],
            "addresses": int(len(owners)), "owners": int(len(np.unique(owners)))}


# --- Print ---

def p_text(p):
    """Return a placebo p-value as text. None of the 2,000 placebo sets beating the estimate means p < 0.001."""
    return "p < 0.001" if p == 0 else f"p = {p:.3f}"


def report(summary):
    """Print the summary."""
    t, o, c = summary["data"], summary["rule_owners"], summary["classifier"]
    print()
    print("Synthetic example summary")
    print(f"Data: {t['weekdays']} weekdays from {t['first_day']} to {t['last_day']}, "
          f"{t['statements']} rate-only statements, {t['minutes']} minutes releases, "
          f"{t['pool']} ordinary weekdays")
    print(f"Rule owners: {o['collectors_found']} of {o['collectors_planted']} planted collectors found, "
          f"{o['deposits_correct']:,} of {o['deposits_planted']:,} deposit addresses mapped to their collector, "
          f"{o['deposits_wrong']} to a wrong one, {o['other_mapped']} other addresses mapped")
    print(f"Classifier: cross-validated AUC {c['auc']:.2f}, OFAC AUC {c['ofac_auc']:.2f}, "
          f"{c['addresses']:,} addresses in {c['owners']:,} owners")
    print(f"RD jump in the circulating share at 14:00 (bandwidth {BANDWIDTH} h, "
          f"placebo p from 2,000 sets of ordinary weekdays)")
    print(f"  {'network':<11} {'statements (burst planted)':>28} {'minutes (no burst)':>22}")
    for net in NETS:
        cells = summary["rd"][net]
        text  = [f"{cells[g]['stat']:+.3f} ({p_text(cells[g]['p'])})" for g in GROUPS]
        print(f"  {net:<11} {text[0]:>28} {text[1]:>22}")
    if summary.get("seconds") is not None:
        print(f"Runtime: {summary['seconds']:.0f} s")


def main():
    """Build, write and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="example folder holding data/ and paper/")
    parser.add_argument("--seconds", type=float, default=None, help="runtime to report")
    options = parser.parse_args()

    data  = options.root / "data"
    daily = data / "daily"
    truth = json.loads((data / "example_truth.json").read_text())
    days  = sorted(p.stem for p in (daily / "cpp" / "edges").glob("*.bin"))

    summary = {
        "data": {"first_day": truth["first_day"], "last_day": truth["last_day"], "weekdays": len(days),
                 "statements": sum(d in days for d in fomc_calendar.GROUPS["rate_only"]),
                 "minutes":    sum(d in days for d in fomc_calendar.GROUPS["minutes"]),
                 "pool":       sum(fomc_calendar.is_ordinary_weekday(d) for d in days)},
        "rule_owners": rule_owners(pq.read_table(daily / "owner_map.parquet"), truth),
        "classifier":  classifier(json.loads((daily / "cpp" / "cv_cpp.json").read_text()),
                                  np.fromfile(daily / "cpp" / "user_c99all.bin", np.uint32)),
        "rd":          rd_cells(json.loads((daily / "hourly_rd.json").read_text())),
        "seconds":     options.seconds,
    }

    (options.root / "summary.json").write_text(json.dumps(summary, indent=1))
    report(summary)


if __name__ == "__main__":
    main()
