"""Check the 92 values stated in the project against the published result tables.

results/tables/final_claims.csv lists, for every stated value, the table, a row filter, the column, the
statistic (value, min or max), the expected number of rows and the value itself. Standard library only.
Run from any folder:  python scripts/verify_results.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9


def read(path):
    with open(ROOT / path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select(rows, text):
    """Filter syntax: column=a|b;other=c, where | means "or" and ; means "and"."""
    for part in filter(None, text.split(";")):
        column, values = part.split("=")
        rows = [r for r in rows if r[column] in values.split("|")]
    return rows


def main():
    tables, wrong, claims = {}, 0, read("results/tables/final_claims.csv")
    for claim in claims:
        rows = select(tables.setdefault(claim["file"], read(claim["file"])), claim["filter"])
        numbers = [float(r[claim["column"]]) for r in rows]
        found = {"value": numbers[0], "min": min(numbers), "max": max(numbers)}[claim["statistic"]] if numbers else None
        if len(rows) != int(claim["rows"]) or found is None or abs(found - float(claim["expected"])) > TOLERANCE:
            wrong += 1
            print("FAIL", claim["claim"], claim["column"], f"{len(rows)} rows, found {found}, stated {claim['expected']}")
    print(f"{len(claims) - wrong} of {len(claims)} stated values match the tables")
    return int(bool(wrong))


if __name__ == "__main__":
    raise SystemExit(main())
