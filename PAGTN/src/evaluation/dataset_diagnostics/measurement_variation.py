"""Audit changes in curated targets after deleting a recorded source or phase.

This is target-construction sensitivity, not source-disjoint model validation.
Original observations, model targets and running experiments are not modified.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


TASKS = ['NP-KV', 'SP-KV', 'MP-KV', 'P-KV',
         'NP-VAN', 'SP-VAN', 'MP-VAN', 'P-VAN']


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(nist, midpolar, output):
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    inputs = [nist, midpolar]
    for origin, path in zip(['nist', 'midpolar'], inputs):
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if origin == 'nist':
                    inchi, endpoint = row['inchi'], row['endpoint']
                    value, recorded_mean = float(row['ri_value']), float(row['ri_mean'])
                    source, phase = row['publication_key'], row['active_phase_key']
                else:
                    inchi, endpoint = row['audit_inchi'], row['audit_endpoint']
                    value = float(row['audit_ri_value'])
                    recorded_mean = float(row['audit_target_mean'])
                    source, phase = row['audit_source_doi'], row['audit_column'].casefold()
                assert math.isfinite(value) and endpoint in TASKS
                key = (inchi, endpoint)
                group = groups.setdefault(key, {
                    'origin': origin, 'values': [], 'recorded_mean': recorded_mean,
                    'sources': defaultdict(list), 'phases': defaultdict(list),
                    'missing_source_records': 0})
                assert group['origin'] == origin
                group['values'].append(value)
                group['phases'][phase].append(value)
                if source:
                    group['sources'][source].append(value)
                else:
                    group['missing_source_records'] += 1
    assert len(groups) == 56952
    assert sum(len(g['values']) for g in groups.values()) == 146840
    target_rows = []
    deletion_details = {'source': [], 'phase': []}
    deletion_coverage = {'source': defaultdict(lambda: {
        'records_removed': 0, 'targets_removed': 0, 'targets_surviving': 0,
        'changes': [], 'complete_source_changes': []}),
        'phase': defaultdict(lambda: {
            'records_removed': 0, 'targets_removed': 0, 'targets_surviving': 0,
            'changes': [], 'complete_source_changes': []})}
    for (inchi, endpoint), group in sorted(groups.items(), key=lambda p: (TASKS.index(p[0][1]), p[0][0])):
        values = group['values']
        n, total = len(values), math.fsum(values)
        mean = total / n
        # Published midpolar target means may differ by half a millionth of an RI unit.
        tolerance = 5e-7 if group['origin'] == 'midpolar' else 1e-9
        if not math.isclose(mean, group['recorded_mean'], abs_tol=tolerance, rel_tol=0):
            raise ValueError(f'Recorded target mean differs from its measurements: {endpoint}')
        target = {'inchi': inchi, 'endpoint': endpoint, 'origin': group['origin'],
                  'n_records': n, 'mean': mean,
                  'sample_sd': statistics.stdev(values) if n > 1 else None,
                  'minimum': min(values), 'maximum': max(values),
                  'known_source_count': len(group['sources']),
                  'missing_source_records': group['missing_source_records'],
                  'named_phase_count': len(group['phases'])}
        for kind, subset_map in [('source', group['sources']), ('phase', group['phases'])]:
            changes = []
            for name, removed in sorted(subset_map.items()):
                coverage = deletion_coverage[kind][(endpoint, name)]
                coverage['records_removed'] += len(removed)
                remaining_n = n - len(removed)
                if not remaining_n:
                    coverage['targets_removed'] += 1
                    continue
                after = (total - math.fsum(removed)) / remaining_n
                delta = after - mean
                absolute = abs(delta)
                changes.append(absolute)
                coverage['targets_surviving'] += 1
                coverage['changes'].append(absolute)
                if not group['missing_source_records']:
                    coverage['complete_source_changes'].append(absolute)
                deletion_details[kind].append({
                    'inchi': inchi, 'endpoint': endpoint, 'removed_group': name,
                    'baseline_records': n, 'removed_records': len(removed),
                    'remaining_records': remaining_n, 'baseline_mean': mean,
                    'remaining_mean': after, 'change': delta,
                    'absolute_change': absolute,
                    'all_sources_recorded': group['missing_source_records'] == 0})
            target[kind + '_deletion_comparable'] = len(subset_map) >= 2 and bool(changes)
            target[kind + '_deletion_max_absolute_change'] = max(changes) if changes else None
        target_rows.append(target)
    summaries = []
    for endpoint in TASKS:
        selected = [r for r in target_rows if r['endpoint'] == endpoint]
        repeated = [r['sample_sd'] for r in selected if r['n_records'] > 1]
        row = {'endpoint': endpoint, 'targets': len(selected),
               'retained_records': sum(r['n_records'] for r in selected),
               'targets_with_multiple_records': len(repeated),
               'median_sample_sd_repeated_targets': quantile(repeated, .5),
               'targets_with_complete_source_metadata': sum(not r['missing_source_records'] for r in selected),
               'targets_with_multiple_known_sources': sum(r['known_source_count'] >= 2 for r in selected),
               'targets_with_multiple_named_phases': sum(r['named_phase_count'] >= 2 for r in selected)}
        for kind in ['source', 'phase']:
            # The publication deletion summary is limited to complete-source targets.
            eligible = [r[kind + '_deletion_max_absolute_change'] for r in selected
                        if r[kind + '_deletion_comparable']
                        and (kind != 'source' or not r['missing_source_records'])]
            row[kind + '_comparable_targets'] = len(eligible)
            row[kind + '_median_max_absolute_target_shift'] = quantile(eligible, .5)
            row[kind + '_p95_max_absolute_target_shift'] = quantile(eligible, .95)
        summaries.append(row)
    write_csv(output / 'endpoint_sensitivity_summary.csv', summaries, list(summaries[0]))
    write_csv(output / 'per_target_sensitivity.csv', target_rows, list(target_rows[0]))
    for kind in ['source', 'phase']:
        fields = ['inchi', 'endpoint', 'removed_group', 'baseline_records',
                  'removed_records', 'remaining_records', 'baseline_mean',
                  'remaining_mean', 'change', 'absolute_change', 'all_sources_recorded']
        write_csv(output / (kind + '_deletion_target_changes.csv'), deletion_details[kind], fields)
        rows = []
        for (endpoint, name), coverage in sorted(deletion_coverage[kind].items()):
            rows.append({'endpoint': endpoint, 'removed_group': name,
                         'records_removed': coverage['records_removed'],
                         'targets_removed': coverage['targets_removed'],
                         'targets_surviving': coverage['targets_surviving'],
                         'median_absolute_change_surviving': quantile(coverage['changes'], .5),
                         'p95_absolute_change_surviving': quantile(coverage['changes'], .95)})
        write_csv(output / (kind + '_deletion_coverage.csv'), rows, list(rows[0]))
    manifest = {'status': 'PASS', 'targets': len(groups), 'records': 146840,
                'analysis_type': 'Target-construction sensitivity; no models fitted or evaluated.',
                'method': 'Delete all records of each recorded publication/DOI or named phase within a target, then recompute its mean. Summarize maximum absolute shift per target; source summary uses only complete-source targets with two or more known keys.',
                'quantile_method': 'Linear interpolation at (n-1)*q.',
                'qualifications': [
                    'Publication keys are recorded-reference strings for NIST and DOI strings for midpolar; citation/phase aliases can remain.',
                    'A source/phase removal that deletes all records removes the target; it is not assigned a zero change.',
                    'Singleton sample SD is undefined and left blank.',
                    'Dispersion reflects compiled observations, including repeated literature values and source-quality limitations; it is not independent laboratory repeatability.',
                    'No midpolar target spans more than one named phase, so within-target column deletion sensitivity is unavailable.',
                    'No original observations, model targets, cache, splits or model artifacts were modified.'],
                'input_sha256': {str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in inputs}}
    (output / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'manifest': manifest, 'endpoint_summaries': summaries}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nist', type=Path, required=True)
    parser.add_argument('--midpolar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.nist, args.midpolar, args.output)
