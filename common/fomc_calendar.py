"""FOMC meeting dates, QT announcement days and minutes release dates.

Inputs:  none, all dates are hard-coded from the Federal Reserve FOMC calendar pages
Outputs: FOMC, QT_ANN, MINUTES_RELEASED, START, GROUPS and is_ordinary_weekday
Usage:   from common import fomc_calendar

The event groups and the comparison pool start in 2021.
The minutes group holds the release dates of the 38 rate-only meetings.
Comparison days exclude every minutes release, also those of QT meetings.
"""
from datetime import date

# --- Dates ---

# All FOMC meeting days (the day of the statement).
FOMC = """2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17""".split()

# Meetings with a balance-sheet (QE or QT) announcement, which are not rate-only.
QT_ANN = {"2021-11-03": "QE taper announced", "2022-01-26": "balance-sheet reduction principles",
          "2022-05-04": "QT2 plan announced", "2024-05-01": "QT taper announced",
          "2025-03-19": "QT slowdown announced", "2025-10-29": "QT end announced"}

# Meeting date -> day its minutes were released.
MINUTES_RELEASED = {
    "2020-01-29": "2020-02-19", "2020-04-29": "2020-05-20", "2020-06-10": "2020-07-01",
    "2020-07-29": "2020-08-19", "2020-09-16": "2020-10-07", "2020-11-05": "2020-11-25",
    "2020-12-16": "2021-01-06", "2021-01-27": "2021-02-17", "2021-03-17": "2021-04-07",
    "2021-04-28": "2021-05-19", "2021-06-16": "2021-07-07", "2021-07-28": "2021-08-18",
    "2021-09-22": "2021-10-13", "2021-11-03": "2021-11-24", "2021-12-15": "2022-01-05",
    "2022-01-26": "2022-02-16", "2022-03-16": "2022-04-06", "2022-05-04": "2022-05-25",
    "2022-06-15": "2022-07-06", "2022-07-27": "2022-08-17", "2022-09-21": "2022-10-12",
    "2022-11-02": "2022-11-23", "2022-12-14": "2023-01-04", "2023-02-01": "2023-02-22",
    "2023-03-22": "2023-04-12", "2023-05-03": "2023-05-24", "2023-06-14": "2023-07-05",
    "2023-07-26": "2023-08-16", "2023-09-20": "2023-10-11", "2023-11-01": "2023-11-21",
    "2023-12-13": "2024-01-03", "2024-01-31": "2024-02-21", "2024-03-20": "2024-04-10",
    "2024-05-01": "2024-05-22", "2024-06-12": "2024-07-03", "2024-07-31": "2024-08-21",
    "2024-09-18": "2024-10-09", "2024-11-07": "2024-11-26", "2024-12-18": "2025-01-08",
    "2025-01-29": "2025-02-19", "2025-03-19": "2025-04-09", "2025-05-07": "2025-05-28",
    "2025-06-18": "2025-07-09", "2025-07-30": "2025-08-20", "2025-09-17": "2025-10-08",
    "2025-10-29": "2025-11-19", "2025-12-10": "2025-12-30", "2026-01-28": "2026-02-18",
    "2026-03-18": "2026-04-08", "2026-04-29": "2026-05-20", "2026-06-17": "2026-07-08",
}



# --- Event groups ---

START = "2021-01-01"  # first day of the event groups and of the comparison pool

_RATE_ONLY = sorted(d for d in FOMC if d not in QT_ANN and d >= START)

GROUPS = {
    "rate_only": _RATE_ONLY,
    "minutes":   sorted(MINUTES_RELEASED[d] for d in _RATE_ONLY),
}

# Every day with FOMC news, either a statement or a minutes release.
_EVENT_DAYS = set(FOMC) | set(MINUTES_RELEASED.values())


def is_ordinary_weekday(day):
    """Return True for a weekday from START that is neither an FOMC day nor a minutes release."""
    return (date.fromisoformat(day).weekday() < 5
            and day >= START
            and day not in _EVENT_DAYS)
