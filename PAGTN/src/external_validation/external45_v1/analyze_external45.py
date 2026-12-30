#!/usr/bin/env python
"""Paired external-validation analysis for the original 45 compounds.

The measured RI values and display metadata are read from the manuscript's
Table 3, but all model comparisons use the full-precision prediction export.
The 45 structures are selected by their pre-existing ``existing_45`` source
label, never by prediction performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPECTED_TRAINING_SHA256 = "3b8a308778480b5de15c79702a641c1cc6b7320a3532afdbfc1e1b909aae8b09"
EXPECTED_MTL_CHECKPOINT_SHA256 = "b223a742487fee92e3d71467f093a895b15cf3e29e6aa90db37a18927cb33ef8"
EXPECTED_STL_CHECKPOINT_SHA256 = "b678dcb3e8736e5efdbcbb7dcbd09d9f3ee8b6d050b9fbf61098dc882e508385"
ENDPOINT = "SP-VAN"
BOOTSTRAP_SEED = 72
BOOTSTRAP_RESAMPLES = 10_000

COHORT_ORDER = (
    "Synthetic mixture",
    "Synthetic natural products",
    "Derivatives and native acids",
)
NIST_ORDER = (
    "NIST RI available",
    "NIST compound; RI unavailable",
    "Not available in NIST",
)
COHORT_COLORS = {
    "Synthetic mixture": "#2f78b7",
    "Synthetic natural products": "#df7b22",
    "Derivatives and native acids": "#7d4aa8",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_number(value: str) -> float:
    value = value.strip().replace(r"\,", "")
    if value in {"", "--", "---"}:
        return np.nan
    return float(value)


def clean_compound_name(cell: str) -> tuple[str, str]:
    marker = re.search(r"\\textsuperscript\{(\*+)\}", cell)
    stars = marker.group(1) if marker else ""
    value = re.sub(r"\s*\\textsuperscript\{\*+\}", "", cell).strip()
    if value.startswith(r"\chemname{") and value.endswith("}"):
        value = value[len(r"\chemname{") : -1]
    value = value.replace(r"$\alpha$", "alpha")
    value = value.replace("$p$", "p").replace("$m$", "m")
    value = value.replace(r"\{", "{").replace(r"\}", "}")
    return value.strip(), stars


def parse_table3(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    label = r"\label{tab:external_validation}"
    start = text.find(label)
    if start < 0:
        raise ValueError(f"Could not find {label} in {path}")
    stop = text.find(r"\end{longtable}", start)
    if stop < 0:
        raise ValueError("Could not find the end of the external-validation table")
    rows = []
    for line in text[start:stop].splitlines():
        match = re.match(r"^\s*(\d+)\s*&.*\\\\\s*$", line)
        if not match:
            continue
        number = int(match.group(1))
        if not 1 <= number <= 45:
            continue
        cells = [cell.strip() for cell in line.rsplit(r"\\", 1)[0].split("&")]
        if len(cells) != 12:
            raise ValueError(f"Expected 12 Table 3 cells in row {number}; found {len(cells)}")
        compound, stars = clean_compound_name(cells[1])
        if stars == "*":
            cohort = COHORT_ORDER[0]
        elif stars == "**":
            cohort = COHORT_ORDER[1]
        elif stars == "***":
            cohort = COHORT_ORDER[2]
        else:
            raise ValueError(f"Row {number} has no predefined experimental-cohort marker")
        nist_group = (
            NIST_ORDER[0] if number <= 29 else
            NIST_ORDER[1] if number <= 33 else NIST_ORDER[2]
        )
        rows.append({
            "compound_no": number,
            "compound_table": compound,
            "cohort": cohort,
            "nist_group": nist_group,
            "cas_no": cells[2],
            "retention_time_min": parse_number(cells[3]),
            "ms_library_match": parse_number(cells[4]),
            "experimental_ri": parse_number(cells[5]),
            "table_mtl_prediction_rounded": parse_number(cells[6]),
            "table_stl_prediction_rounded": parse_number(cells[7]),
            "literature_ri": parse_number(cells[8]),
        })
    result = pd.DataFrame(rows).sort_values("compound_no").reset_index(drop=True)
    if result.compound_no.tolist() != list(range(1, 46)):
        raise ValueError("Table 3 must contain exactly the original compounds 1 through 45")
    return result


def prepare_dataset(
    table: pd.DataFrame,
    mapping_path: Path,
    prediction_path: Path,
    fragment_path: Path | None,
) -> pd.DataFrame:
    mapping = pd.read_csv(mapping_path)
    mapping = mapping[mapping["source_dataset"].eq("existing_45")].copy()
    mapping["compound_no"] = pd.to_numeric(mapping["source_compound_no"], errors="raise").astype(int)
    if len(mapping) != 45 or mapping.compound_no.nunique() != 45:
        raise ValueError("The existing_45 identity mapping is not one-to-one for 45 compounds")
    keep = [
        "compound_no", "structure_id", "Compound Name", "smiles",
        "connectivity_smiles", "inchi", "inchikey", "molecular_formula",
        "molecular_weight", "review_required",
    ]
    mapping = mapping[keep].rename(columns={"Compound Name": "compound_mapping"})
    predictions = pd.read_csv(prediction_path)
    required = {"structure_id", "pred_mtl_SP-VAN", "pred_stl_SP-VAN"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Prediction export lacks columns: {sorted(required - set(predictions.columns))}")
    if predictions.structure_id.duplicated().any():
        raise ValueError("Prediction export contains duplicate structure_id values")
    result = table.merge(mapping, on="compound_no", how="left", validate="one_to_one")
    result = result.merge(
        predictions[["structure_id", "pred_mtl_SP-VAN", "pred_stl_SP-VAN"]],
        on="structure_id", how="left", validate="one_to_one",
    )
    if result[["structure_id", "pred_mtl_SP-VAN", "pred_stl_SP-VAN"]].isna().any().any():
        raise ValueError("At least one original compound did not receive both predictions")
    if result.review_required.astype(str).str.lower().isin({"true", "1"}).any():
        raise ValueError("An original 45-compound structure remains flagged for identity review")
    for prefix in ("mtl", "stl"):
        precise = result[f"pred_{prefix}_SP-VAN"].to_numpy(float)
        displayed = result[f"table_{prefix}_prediction_rounded"].to_numpy(float)
        if not np.all(np.abs(precise - displayed) < 0.501):
            bad = result.loc[np.abs(precise - displayed) >= 0.501, "compound_no"].tolist()
            raise ValueError(f"Full-precision {prefix.upper()} predictions disagree with Table 3: {bad}")
    result = result.rename(columns={
        "pred_mtl_SP-VAN": "mtl_prediction",
        "pred_stl_SP-VAN": "stl_prediction",
    })
    result["mtl_signed_error"] = result.experimental_ri - result.mtl_prediction
    result["stl_signed_error"] = result.experimental_ri - result.stl_prediction
    result["mtl_absolute_error"] = result.mtl_signed_error.abs()
    result["stl_absolute_error"] = result.stl_signed_error.abs()
    result["delta_ae_stl_minus_mtl"] = result.stl_absolute_error - result.mtl_absolute_error
    tolerance = 1e-12
    result["lower_absolute_error"] = np.where(
        result.delta_ae_stl_minus_mtl > tolerance, "GCRI-MTL",
        np.where(result.delta_ae_stl_minus_mtl < -tolerance, "PAGTN-STL", "Tie"),
    )
    if fragment_path is not None and fragment_path.is_file():
        fragments = pd.read_csv(fragment_path)
        fragments["compound_no"] = pd.to_numeric(fragments["No"], errors="raise").astype(int)
        fragments = fragments[["compound_no", "dominant_fragment", "detected_fragments"]]
        result = result.merge(fragments, on="compound_no", how="left", validate="one_to_one")
    return result


def add_rdkit_analysis(data: pd.DataFrame, training_path: Path) -> tuple[pd.DataFrame, dict]:
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.DataStructs import BulkTanimotoSimilarity
    except ImportError as error:
        raise RuntimeError("RDKit is required for applicability-domain analysis") from error

    training_hash = sha256_file(training_path)
    if training_hash != EXPECTED_TRAINING_SHA256:
        raise RuntimeError(
            f"Unexpected leakage-controlled training table SHA-256: {training_hash}"
        )
    train = pd.read_csv(training_path, usecols=["compound_name", "smiles"])
    training_csv_rows = len(train)
    train = train.dropna(subset=["smiles"]).drop_duplicates("smiles").reset_index(drop=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    train_fingerprints, train_rows, invalid_training = [], [], 0
    for row in train.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(row.smiles))
        if molecule is None:
            invalid_training += 1
            continue
        train_fingerprints.append(generator.GetFingerprint(molecule))
        train_rows.append((row.compound_name, row.smiles))
    if not train_fingerprints:
        raise RuntimeError("No valid training fingerprints were generated")

    descriptors, similarities = [], []
    for row in data.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(row.smiles))
        if molecule is None:
            raise ValueError(f"Invalid external SMILES for compound {row.compound_no}: {row.smiles}")
        fingerprint = generator.GetFingerprint(molecule)
        scores = np.asarray(BulkTanimotoSimilarity(fingerprint, train_fingerprints), dtype=float)
        nearest_index = int(scores.argmax())
        nearest_name, nearest_smiles = train_rows[nearest_index]
        similarities.append({
            "compound_no": row.compound_no,
            "nearest_training_tanimoto": float(scores[nearest_index]),
            "nearest_training_compound": nearest_name,
            "nearest_training_smiles": nearest_smiles,
        })
        descriptors.append({
            "compound_no": row.compound_no,
            "rdkit_mol_wt": float(Descriptors.MolWt(molecule)),
            "heavy_atom_count": int(molecule.GetNumHeavyAtoms()),
            "h_bond_donors": int(Lipinski.NumHDonors(molecule)),
            "h_bond_acceptors": int(Lipinski.NumHAcceptors(molecule)),
            "rotatable_bonds": int(Lipinski.NumRotatableBonds(molecule)),
            "ring_count": int(Lipinski.RingCount(molecule)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(molecule)),
            "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(molecule)),
        })
    data = data.merge(pd.DataFrame(similarities), on="compound_no", validate="one_to_one")
    data = data.merge(pd.DataFrame(descriptors), on="compound_no", validate="one_to_one")
    metadata = {
        "training_csv_sha256": training_hash,
        "training_csv_rows": int(training_csv_rows),
        "unique_nonmissing_training_smiles": int(len(train)),
        "valid_unique_training_fingerprints": int(len(train_fingerprints)),
        "invalid_training_smiles": int(invalid_training),
        "fingerprint": "Morgan count-independent bit fingerprint, radius 2, 2048 bits",
    }
    return data, metadata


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


def metrics(data: pd.DataFrame, *, label: str, family: str, seed: int) -> dict:
    delta = data.delta_ae_stl_minus_mtl.to_numpy(float)
    ci_low, ci_high = bootstrap_mean(delta, seed=seed, n_bootstrap=BOOTSTRAP_RESAMPLES)
    mtl_error = data.mtl_signed_error.to_numpy(float)
    stl_error = data.stl_signed_error.to_numpy(float)
    return {
        "group_family": family,
        "group": label,
        "n": int(len(data)),
        "mtl_mae": float(np.mean(np.abs(mtl_error))),
        "stl_mae": float(np.mean(np.abs(stl_error))),
        "delta_mae_stl_minus_mtl": float(np.mean(delta)),
        "delta_mae_ci_low": ci_low,
        "delta_mae_ci_high": ci_high,
        "mtl_median_ae": float(np.median(np.abs(mtl_error))),
        "stl_median_ae": float(np.median(np.abs(stl_error))),
        "mtl_rmse": float(np.sqrt(np.mean(mtl_error ** 2))),
        "stl_rmse": float(np.sqrt(np.mean(stl_error ** 2))),
        "mtl_mean_signed_error": float(np.mean(mtl_error)),
        "stl_mean_signed_error": float(np.mean(stl_error)),
        "mtl_lower_ae_count": int((delta > 0).sum()),
        "stl_lower_ae_count": int((delta < 0).sum()),
        "tie_count": int((delta == 0).sum()),
    }


def rank_correlation(x: pd.Series, y: pd.Series) -> float:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3:
        return np.nan
    return float(frame.x.rank(method="average").corr(frame.y.rank(method="average")))


def bootstrap_rank_correlation(
    x: np.ndarray, y: np.ndarray, *, seed: int, n_bootstrap: int
) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    frame = pd.DataFrame({"x": x[valid], "y": y[valid]})
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        sampled = frame.iloc[rng.integers(0, len(frame), size=len(frame))]
        rho = rank_correlation(sampled.x.reset_index(drop=True), sampled.y.reset_index(drop=True))
        if np.isfinite(rho):
            values.append(rho)
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def build_metric_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pd.DataFrame([metrics(data, label="All 45 compounds", family="Overall", seed=72)])
    rows, offset = [], 0
    for family, column, order in (
        ("Experimental cohort", "cohort", COHORT_ORDER),
        ("NIST availability", "nist_group", NIST_ORDER),
    ):
        for label in order:
            subset = data[data[column].eq(label)]
            rows.append(metrics(subset, label=label, family=family, seed=1000 + offset))
            offset += 1
    return overall, pd.DataFrame(rows)


def build_descriptor_associations(data: pd.DataFrame) -> pd.DataFrame:
    features = {
        "nearest_training_tanimoto": "Maximum training-set Tanimoto similarity",
        "experimental_ri": "Experimental RI",
        "retention_time_min": "Retention time",
        "ms_library_match": "MS library match score",
        "rdkit_mol_wt": "Molecular weight",
        "heavy_atom_count": "Heavy-atom count",
        "h_bond_donors": "Hydrogen-bond donors",
        "h_bond_acceptors": "Hydrogen-bond acceptors",
        "rotatable_bonds": "Rotatable bonds",
        "ring_count": "Ring count",
        "tpsa": "Topological polar surface area",
        "fraction_csp3": "Fraction Csp3",
    }
    rows = []
    for column, label in features.items():
        if column not in data.columns:
            continue
        valid = data[[column, "delta_ae_stl_minus_mtl"]].dropna()
        rows.append({
            "feature": column,
            "display_feature": label,
            "n": int(len(valid)),
            "spearman_rho": rank_correlation(
                valid[column].reset_index(drop=True),
                valid.delta_ae_stl_minus_mtl.reset_index(drop=True),
            ),
        })
    result = pd.DataFrame(rows)
    result["absolute_spearman_rho"] = result.spearman_rho.abs()
    return result.sort_values("absolute_spearman_rho", ascending=False).reset_index(drop=True)


def draw_figure(
    data: pd.DataFrame,
    overall: pd.DataFrame,
    cohorts: pd.DataFrame,
    output_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), constrained_layout=True)
    axes = np.atleast_1d(axes)

    ranked = data.sort_values("delta_ae_stl_minus_mtl").reset_index(drop=True)
    colors = np.where(ranked.delta_ae_stl_minus_mtl >= 0, "#268a5b", "#c95d3a")
    axes[0].bar(np.arange(len(ranked)), ranked.delta_ae_stl_minus_mtl, color=colors, width=0.86)
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set_xlabel("Compounds ranked by paired error difference")
    axes[0].set_ylabel(r"$|e_{STL}|-|e_{MTL}|$ (RI units)")
    axes[0].set_title("A  Compound-level comparison", loc="left", fontweight="bold")
    axes[0].set_xticks([])
    label_rows = pd.concat([ranked.head(5), ranked.tail(5)]).drop_duplicates("compound_no")
    for index, row in label_rows.iterrows():
        value = row.delta_ae_stl_minus_mtl
        axes[0].annotate(
            str(int(row.compound_no)), (index, value), xytext=(0, 3 if value >= 0 else -4),
            textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top",
            fontsize=7,
        )
    axes[0].text(
        0.02, 0.98, "Positive: MTL lower error\nNegative: STL lower error",
        transform=axes[0].transAxes, ha="left", va="top", fontsize=8,
    )

    forest = pd.concat([
        overall,
        cohorts[cohorts.group_family.eq("Experimental cohort")],
        cohorts[cohorts.group_family.eq("NIST availability")],
    ], ignore_index=True)
    y = np.arange(len(forest))[::-1]
    effect = forest.delta_mae_stl_minus_mtl.to_numpy(float)
    lower = effect - forest.delta_mae_ci_low.to_numpy(float)
    upper = forest.delta_mae_ci_high.to_numpy(float) - effect
    axes[1].errorbar(
        effect, y, xerr=np.vstack([lower, upper]), fmt="o", color="#1f4e79",
        ecolor="#7699b7", elinewidth=1.3, capsize=2.5,
    )
    axes[1].axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    axes[1].set_yticks(y, labels=[f"{row.group} (n={row.n})" for row in forest.itertuples()])
    axes[1].set_xlabel(r"Paired $\Delta$MAE = MAE$_{STL}$ - MAE$_{MTL}$")
    axes[1].set_title("B  Cohort estimates (95% bootstrap CI)", loc="left", fontweight="bold")

    for label, axis in zip("AB", axes):
        axis.tick_params(direction="out", length=3)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            output_dir / f"Figure_S_external45_paired_error_analysis.{extension}",
            dpi=400, bbox_inches="tight",
        )
    plt.close(figure)


def latex_escape(value: str) -> str:
    return value.replace("&", r"\&").replace("%", r"\%")


def write_si_table(overall: pd.DataFrame, cohorts: pd.DataFrame, destination: Path) -> None:
    rows = pd.concat([
        overall,
        cohorts[cohorts.group_family.eq("Experimental cohort")],
    ], ignore_index=True)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Paired external-validation performance for the original 45-compound panel.}",
        r"\label{tab:external45_paired_metrics}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        "Cohort & $n$ & GCRI--MTL MAE & PAGTN-STL MAE & $\\Delta$MAE & 95\\% CI & MTL/STL wins \\\\",
        r"\midrule",
    ]
    for row in rows.itertuples():
        lines.append(
            f"{latex_escape(row.group)} & {row.n} & {row.mtl_mae:.2f} & {row.stl_mae:.2f} & "
            f"{row.delta_mae_stl_minus_mtl:.2f} & "
            f"[{row.delta_mae_ci_low:.2f}, {row.delta_mae_ci_high:.2f}] & "
            f"{row.mtl_lower_ae_count}/{row.stl_lower_ae_count} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{minipage}{0.98\linewidth}",
        r"\footnotesize $\Delta$MAE is PAGTN-STL MAE minus GCRI--MTL MAE; positive values favor GCRI--MTL. Confidence intervals use 10,000 paired compound-level bootstrap resamples. Cohort comparisons are exploratory.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    destination.write_text("\n".join(lines), encoding="utf-8")


def write_summary(
    data: pd.DataFrame,
    overall: pd.DataFrame,
    cohorts: pd.DataFrame,
    similarity_summary: dict | None,
    destination: Path,
) -> None:
    total = overall.iloc[0]
    top_unfavorable = data.nsmallest(5, "delta_ae_stl_minus_mtl")
    top_total = float((-top_unfavorable.delta_ae_stl_minus_mtl).sum())
    lines = [
        "# Original 45-compound paired external-validation analysis",
        "",
        f"The endpoint is {ENDPOINT}. All 45 compounds were fixed by the original experimental panel, not selected using model errors.",
        "",
        "## Primary paired result",
        "",
        f"GCRI-MTL MAE was {total.mtl_mae:.2f} RI units and PAGTN-STL MAE was {total.stl_mae:.2f} RI units. "
        f"The paired delta MAE (STL minus MTL; positive favors MTL) was {total.delta_mae_stl_minus_mtl:.2f} "
        f"RI units (95% paired-bootstrap CI {total.delta_mae_ci_low:.2f} to {total.delta_mae_ci_high:.2f}).",
        f"GCRI-MTL had lower absolute error for {int(total.mtl_lower_ae_count)} compounds, PAGTN-STL for "
        f"{int(total.stl_lower_ae_count)}, with {int(total.tie_count)} exact full-precision ties.",
        f"Median absolute errors were {total.mtl_median_ae:.2f} (MTL) and {total.stl_median_ae:.2f} (STL).",
        "",
        "## Concentration of the difference",
        "",
        f"The five largest MTL-unfavorable paired differences sum to {top_total:.2f} RI units. "
        "This concentration should be described as an outlier/generalization pattern rather than evidence of universal STL superiority.",
        "",
    ]
    for row in top_unfavorable.itertuples():
        lines.append(
            f"- No. {row.compound_no}, {row.compound_table}: MTL AE {row.mtl_absolute_error:.2f}, "
            f"STL AE {row.stl_absolute_error:.2f}, paired difference {row.delta_ae_stl_minus_mtl:.2f}."
        )
    lines.extend(["", "## Predefined experimental cohorts", ""])
    for row in cohorts[cohorts.group_family.eq("Experimental cohort")].itertuples():
        lines.append(
            f"- {row.group} (n={row.n}): MTL MAE {row.mtl_mae:.2f}, STL MAE {row.stl_mae:.2f}, "
            f"delta MAE {row.delta_mae_stl_minus_mtl:.2f} "
            f"(95% CI {row.delta_mae_ci_low:.2f} to {row.delta_mae_ci_high:.2f})."
        )
    if similarity_summary is not None:
        lines.extend([
            "", "## Applicability-domain association", "",
            f"The Spearman association between maximum training-set Tanimoto similarity and the paired error difference was "
            f"rho={similarity_summary['spearman_rho']:.3f} "
            f"(95% compound-bootstrap CI {similarity_summary['ci_low']:.3f} to {similarity_summary['ci_high']:.3f}).",
        ])
    lines.extend([
        "", "## Interpretation guardrails", "",
        "- The 45 compounds remain a locked external evaluation panel; they must not be used for hyperparameter selection, checkpoint selection, or model revision.",
        "- Cohort, functional-group, descriptor, and similarity analyses are post hoc and exploratory; they identify hypotheses, not causal mechanisms.",
        "- The result concerns the SP-VAN endpoint and should not be generalized to all eight endpoints.",
        "- The external finding should be interpreted alongside the five-fold SP-VAN result, where PAGTN-STL also had lower MAE than GCRI-MTL.",
        "",
    ])
    destination.write_text("\n".join(lines), encoding="utf-8")


def write_si_results_text(
    overall: pd.DataFrame,
    cohorts: pd.DataFrame,
    similarity_summary: dict | None,
    destination: Path,
) -> None:
    total = overall.iloc[0]
    natural = cohorts[cohorts.group.eq("Synthetic natural products")].iloc[0]
    text = rf"""\subsection{{Paired error analysis of the original 45-compound external panel}}

The original 45-compound experimental panel was analyzed without using its
measurements for model selection or revision. For each compound, the paired
absolute-error difference was defined as
$\Delta AE=|e_{{\mathrm{{STL}}}}|-|e_{{\mathrm{{MTL}}}}|$, such that positive
values favored GCRI--MTL. Across the 45 compounds, GCRI--MTL and PAGTN-STL
yielded MAEs of {total.mtl_mae:.2f} and {total.stl_mae:.2f} RI units,
respectively ($\Delta$MAE={total.delta_mae_stl_minus_mtl:.2f}; 95\% paired
compound-bootstrap CI, {total.delta_mae_ci_low:.2f} to
{total.delta_mae_ci_high:.2f}). GCRI--MTL had the lower absolute error for
{int(total.mtl_lower_ae_count)} compounds and PAGTN-STL for
{int(total.stl_lower_ae_count)} compounds. The aggregate difference was
concentrated in a limited number of compounds rather than reflecting uniform
STL superiority. In the predefined synthetic-natural-product cohort,
the corresponding MAEs were {natural.mtl_mae:.2f} and {natural.stl_mae:.2f}
RI units ($\Delta$MAE={natural.delta_mae_stl_minus_mtl:.2f}; exploratory 95\%
CI, {natural.delta_mae_ci_low:.2f} to {natural.delta_mae_ci_high:.2f}).
Because the cohort and descriptor analyses were post hoc and the subgroups were
small, they were interpreted as hypothesis-generating rather than causal
explanations of negative transfer.

\input{{Tables/Table_S_external45_paired_metrics.tex}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{Figures/SI/Figure_S_external45_paired_error_analysis.pdf}}
\caption{{Paired comparison of GCRI--MTL and PAGTN-STL errors for the original
45-compound external SP--VAN panel. (A) Compound-level differences in absolute
error, defined as $|e_{{\mathrm{{STL}}}}|-|e_{{\mathrm{{MTL}}}}|$; positive values
favor GCRI--MTL. Numbers identify the compounds with the five largest
differences in each direction in Table~\ref{{tab:external_validation}}.
(B) Mean paired differences for the complete panel and predefined experimental
and NIST-availability cohorts; bars denote 95\% paired compound-bootstrap
intervals from 10,000 resamples. Cohort comparisons are exploratory and do not
establish causal mechanisms.}}
\label{{fig:external45_paired_analysis}}
\end{{figure}}
"""
    destination.write_text(text, encoding="utf-8")


def write_main_text_summary(overall: pd.DataFrame, destination: Path) -> None:
    total = overall.iloc[0]
    text = (
        "Across the original 45-compound external SP--VAN panel, GCRI--MTL and "
        f"PAGTN-STL yielded MAEs of {total.mtl_mae:.2f} and {total.stl_mae:.2f} RI units, "
        f"respectively (paired $\\Delta$MAE, STL minus MTL, {total.delta_mae_stl_minus_mtl:.2f}; "
        f"95\\% bootstrap CI, {total.delta_mae_ci_low:.2f} to {total.delta_mae_ci_high:.2f}). "
        "Compound- and cohort-level analyses are provided in the Supporting Information.\n"
    )
    destination.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-tex", type=Path, required=True)
    parser.add_argument("--identity-mapping", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-provenance", type=Path, required=True)
    parser.add_argument("--mtl-provenance", type=Path, required=True)
    parser.add_argument("--fragment-groups", type=Path)
    parser.add_argument("--training-csv", type=Path)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/external45_paired_analysis_20260915"),
    )
    parser.add_argument("--skip-similarity", action="store_true")
    args = parser.parse_args()

    inputs = [
        args.main_tex, args.identity_mapping, args.predictions,
        args.prediction_provenance, args.mtl_provenance,
    ]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    table = parse_table3(args.main_tex)
    data = prepare_dataset(table, args.identity_mapping, args.predictions, args.fragment_groups)
    rdkit_metadata, similarity_summary = None, None
    if not args.skip_similarity:
        if args.training_csv is None or not args.training_csv.is_file():
            raise FileNotFoundError("--training-csv is required unless --skip-similarity is used")
        data, rdkit_metadata = add_rdkit_analysis(data, args.training_csv)
        rho = rank_correlation(data.nearest_training_tanimoto, data.delta_ae_stl_minus_mtl)
        ci_low, ci_high = bootstrap_rank_correlation(
            data.nearest_training_tanimoto.to_numpy(float),
            data.delta_ae_stl_minus_mtl.to_numpy(float),
            seed=BOOTSTRAP_SEED + 9000,
            n_bootstrap=BOOTSTRAP_RESAMPLES,
        )
        similarity_summary = {"spearman_rho": rho, "ci_low": ci_low, "ci_high": ci_high}

    overall, cohorts = build_metric_tables(data)
    descriptor_associations = build_descriptor_associations(data)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output / "external45_compound_level_results.csv", index=False)
    overall.to_csv(output / "external45_overall_metrics.csv", index=False)
    cohorts.to_csv(output / "external45_cohort_metrics.csv", index=False)
    descriptor_associations.to_csv(
        output / "external45_descriptor_associations.csv", index=False
    )
    data.nsmallest(10, "delta_ae_stl_minus_mtl").to_csv(
        output / "external45_top_mtl_unfavorable.csv", index=False
    )
    data.nlargest(10, "delta_ae_stl_minus_mtl").to_csv(
        output / "external45_top_mtl_favorable.csv", index=False
    )
    draw_figure(data, overall, cohorts, output)
    write_si_table(overall, cohorts, output / "Table_S_external45_paired_metrics.tex")
    write_summary(data, overall, cohorts, similarity_summary, output / "external45_analysis_summary.md")
    write_si_results_text(
        overall, cohorts, similarity_summary, output / "SI_external45_results_text.tex"
    )
    write_main_text_summary(overall, output / "main_text_external45_summary.tex")

    provenance = json.loads(args.prediction_provenance.read_text(encoding="utf-8"))
    mtl_provenance = json.loads(args.mtl_provenance.read_text(encoding="utf-8"))
    stl_provenance = provenance.get("stl_checkpoints", {}).get(ENDPOINT, {})
    checkpoint_provenance_matches = (
        mtl_provenance.get("checkpoint_sha256") == EXPECTED_MTL_CHECKPOINT_SHA256
        and stl_provenance.get("sha256") == EXPECTED_STL_CHECKPOINT_SHA256
    )
    audit = {
        "status": "PASS",
        "analysis_version": "external45_paired_v1",
        "endpoint": ENDPOINT,
        "compound_selection": "All structures whose prespecified source_dataset is existing_45",
        "n_compounds": int(len(data)),
        "delta_definition": "absolute_error_STL - absolute_error_MTL; positive favors GCRI-MTL",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "input_sha256": {str(path.resolve()): sha256_file(path) for path in inputs},
        "prediction_checkpoints": {
            "GCRI-MTL": {
                "path": mtl_provenance.get("checkpoint"),
                "sha256": mtl_provenance.get("checkpoint_sha256"),
            },
            "PAGTN-STL SP-VAN": stl_provenance,
        },
        "rdkit_applicability_analysis": rdkit_metadata,
        "similarity_summary": similarity_summary,
        "checks": {
            "exact_original_45_compounds": len(data) == 45 and data.compound_no.nunique() == 45,
            "full_precision_predictions_match_display_table": True,
            "no_structure_review_flags": True,
            "paired_errors_complete": not data[["mtl_absolute_error", "stl_absolute_error"]].isna().any().any(),
            "frozen_checkpoint_provenance_matches": checkpoint_provenance_matches,
        },
    }
    if not all(audit["checks"].values()):
        audit["status"] = "FAIL"
    (output / "analysis_provenance.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    if audit["status"] != "PASS":
        raise RuntimeError("External 45-compound audit failed")


if __name__ == "__main__":
    main()
