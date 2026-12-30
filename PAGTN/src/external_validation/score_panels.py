"""Compare paired PAGTN errors on the two external RI panels."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000


SEMI_COLUMNS = ("measured_RI", "PAGTN_STL_predicted_RI", "PAGTN_MTL_predicted_RI")
POLAR_COLUMNS = (
    "Experimental RI",
    "Fresh PAGTN-STL predicted polar VDK RI",
    "Fresh PAGTN-MTL predicted polar VDK RI",
)
REFERENCE_RUNS = ("Set 2-R1", "Set 2-R2", "Set 3")
ALKANES = {"undecane", "dodecane", "tridecane"}


def bootstrap_mean(values: np.ndarray, *, seed: int, n_bootstrap: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    batch = max(1, min(1000, int(8_000_000 / max(1, len(values)))))
    estimates = np.empty(n_bootstrap, dtype=float)
    for start in range(0, n_bootstrap, batch):
        stop = min(n_bootstrap, start + batch)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[indices].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(set(columns) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        return list(reader)


def score(panel, subset, rows, columns, seed):
    values = np.asarray([[float(row[key]) for key in columns] for row in rows])
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid RI values in {panel}: {subset}")
    errors = np.abs(values[:, :1] - values[:, 1:])
    delta = errors[:, 0] - errors[:, 1]
    low, high = bootstrap_mean(delta, seed=seed, n_bootstrap=BOOTSTRAP_RESAMPLES)
    stl, mtl = errors.mean(axis=0)
    return (panel, subset, len(rows), *(f"{x:.2f}" for x in (stl, mtl, delta.mean(), low, high)))


def reference_scores(reference, measurements, run):
    by_cas = {row["CAS_as_reported"]: row for row in reference}
    if len(by_cas) != len(reference):
        raise ValueError("Reference-mixture scoring CAS identifiers must be unique")
    return [
        {**by_cas[row["CAS_as_reported"]], "measured_RI": row["RI_as_reported"]}
        for row in measurements
        if row["run"] == run and row["eligible_record"] == "1"
    ]


def semi_nonpolar_groups(rows, measurements):
    evaluated = [row for row in rows if row["scoring_status"] == "Scored"]
    reference = [row for row in evaluated if row["cohort"] == "Reference mixture"]
    if len(evaluated) != 45 or len(reference) != 18:
        raise ValueError("Use the final 45-species scoring CSV with 18 reference-mixture analytes")
    yield "All compounds", evaluated, 72
    yield "Reference mixture, Set 1", reference, 1000
    for run in REFERENCE_RUNS:
        yield f"Reference mixture, {run}", reference_scores(reference, measurements, run), 72
    for cohort, seed in (("Additional underivatized analytes", 1001), ("TMS derivatives/native acids", 1002)):
        yield cohort, [row for row in evaluated if row["cohort"] == cohort], seed
    yield "Candidate TMS positional isomers", [row for row in evaluated if row["candidate_TMS_positional_isomer"] == "Yes"], 72
    yield "Other scored species", [row for row in evaluated if row["candidate_TMS_positional_isomer"] == "No"], 72


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semi-nonpolar", type=Path, required=True, help="Final scored analyte CSV")
    parser.add_argument("--reference-mixture", type=Path, required=True, help="Reference-mixture bracketing CSV")
    parser.add_argument("--polar", type=Path, required=True, help="Final polar experimental and prediction CSV")
    args = parser.parse_args()

    try:
        semi_nonpolar = read_csv(args.semi_nonpolar, (
            *SEMI_COLUMNS, "CAS_as_reported", "scoring_status", "cohort",
            "candidate_TMS_positional_isomer",
        ))
        measurements = read_csv(args.reference_mixture, (
            "CAS_as_reported", "RI_as_reported", "run", "eligible_record",
        ))
        polar = read_csv(args.polar, ("Compound", *POLAR_COLUMNS))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    polar_subset = [row for row in polar if row["Compound"].strip().lower() not in ALKANES]
    if len(polar) != 37 or len(polar_subset) != 34:
        raise ValueError("Use the final 37-species polar CSV with three calibration alkanes")
    rows = [
        score("Semi-nonpolar", label, values, SEMI_COLUMNS, seed)
        for label, values, seed in semi_nonpolar_groups(semi_nonpolar, measurements)
    ]
    rows.extend([
        score("Polar", "All compounds", polar, POLAR_COLUMNS, 72),
        score("Polar", "Excluding three n-alkanes", polar_subset, POLAR_COLUMNS, 72),
    ])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("panel", "subset", "n", "stl_mae", "mtl_mae", "delta_stl_minus_mtl", "ci_lower", "ci_upper"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
