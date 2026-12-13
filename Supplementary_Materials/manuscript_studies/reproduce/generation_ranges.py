"""Summarize the original case inputs for the 1,000 study-layout families.

Usage: python generation_ranges.py DATASET/ edition/
The split file identifies the families. Read all ten candidates in each family,
including candidates that do not occur in a retained task split.
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path


def case_ranges(case):
    geometry_case = case.name.endswith('_lc0')
    min_pressure = float('inf')
    max_pressure = 0.0
    num_positive = 0
    panel = case / 'Panel.csv'
    if panel.exists():
        with panel.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                q = float(row['Loading_kN_per_m2'])
                if q > 0:
                    min_pressure = min(min_pressure, q)
                    max_pressure = max(max_pressure, q)
                    num_positive += 1
    geometry = None
    dims = [0.0] * 3
    foot_x, level_z = set(), set()
    working = 0.0
    impact = 0.0
    with (case / 'Joint_coordinate_FEM.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        work, imp = map(header.index, ('working_load_kN', 'impact_load_kN'))
        ix, iy, iz, kind = map(header.index, ('X', 'Y', 'Z', 'Connection_Type'))
        for row in reader:
            working = max(working, float(row[work]))
            impact = max(impact, float(row[imp]))
            if geometry_case:
                x, y, z = float(row[ix]), float(row[iy]), float(row[iz])
                dims = [max(dims[0], x), max(dims[1], y), max(dims[2], z)]
                if row[kind] == 'standard-base':
                    foot_x.add(x)
                if row[kind] == 'standard-ledger':
                    level_z.add(z)
    if geometry_case:
        geometry = dims + [len(foot_x) - 1, len(level_z)]
    return geometry, min_pressure, max_pressure, num_positive, working, impact


def main(dataset, edition):
    with (edition / 'data/scaffold_case_splits.csv').open(encoding='utf8') as stream:
        families = sorted({r['layout'].split('_lc')[0] for r in csv.DictReader(stream)})
    cases = [dataset / f'{family}_lc{lc}' for family in families for lc in range(10)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(case_ranges, cases))
    geo = [r[0] for r in rows if r[0]]
    pressure = [r for r in rows if r[3]]
    counts = Counter(('live' if row[4] or row[5] else 'self_weight_only') for row in rows)
    result = {
        'base_layouts': len(families), 'candidate_cases': len(cases),
        'observed_geometry': dict(zip(('length_m','width_m','height_m','bays','ledger_levels'),
                                      ([min(x),max(x)] for x in zip(*geo)))),
        'positive_panel_pressure_kPa': [min(r[1] for r in pressure), max(r[2] for r in pressure)],
        'cases_with_pressure': len(pressure),
        'loaded_panels': sum(r[3] for r in pressure),
        'max_nodal_working_kN': max(r[4] for r in rows),
        'max_nodal_impact_kN': max(r[5] for r in rows),
        'gravity_load_counts': dict(counts),
    }
    with (dataset / 'parameter_justification.csv').open(encoding='utf-8-sig') as stream:
        settings = {r['parameter']: float(r['used_value']) for r in csv.DictReader(stream)}
    prefixes = ('L', 'W', 'H', 'kao_E', 'mao_E', 'kao_od', 'mao_od', 'kao_th', 'mao_th',
                'working_load', 'impact_drop', 'impact_load')
    bounds = [prefix+'_'+suffix for prefix,suffix in itertools.product(prefixes, ('min','max'))]
    selected = bounds + ['link_kz_clip_lo','link_kz_clip_hi','link_kz_wide_lo','link_kz_wide_hi',
                         'link_krot_median','num_layouts','load_cases_per_layout']
    result['used_values_from_archive_parameter_register'] = {k:settings[k] for k in selected}
    dest = edition / 'data/evidence/mechanics/generation_ranges.json'
    dest.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('edition', type=Path)
    options = parser.parse_args()
    main(options.dataset, options.edition)
