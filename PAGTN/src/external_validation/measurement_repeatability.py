"""Summarize paired RI differences for eligible reference-mixture measurements."""

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys


def summarize(measurements):
    runs = {}
    with measurements.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["eligible_record"] == "1":
                run = runs.setdefault(row["run"], {})
                identifier = row["CAS_as_reported"]
                if identifier in run:
                    raise ValueError(f"Duplicate measurement in {row['run']}: {identifier}")
                run[identifier] = float(row["RI_as_reported"])

    for left, right in (("Set 2-R1", "Set 2-R2"), ("Set 1", "Set 3")):
        first, second = runs[left], runs[right]
        shared = sorted(first.keys() & second.keys())
        if not shared:
            raise ValueError(f"No eligible analytes shared by {left} and {right}")
        differences = [abs(first[key] - second[key]) for key in shared]
        yield left, right, len(shared), min(differences), max(differences), mean(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("first_run", "second_run", "n", "min_absolute_difference",
                     "max_absolute_difference", "mean_absolute_difference"))
    writer.writerows(summarize(args.measurements))


if __name__ == "__main__":
    main()
