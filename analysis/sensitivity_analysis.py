from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from common import RULE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path,
                    default=Path('data/biological_equations.tsv'))
    ap.add_argument('--results', type=Path, default=Path('results'))
    args = ap.parse_args()
    tdir = args.results/'tables'

    unique = pd.read_csv(tdir/'unique_canonical_biological_functions.csv')
    dist = pd.read_csv(tdir/'rule_to_biological_function_distances.csv')
    cs = pd.read_csv(tdir/'class_translation_summary.csv')

    # Occurrence-weighted class scores using stored occurrence counts.
    occ = unique[['k', 'a', 'i', 'canonical_pattern', 'occurrences']]
    d = dist.merge(occ, on=['k', 'a', 'i', 'canonical_pattern'], how='left')
    rows = []
    for (k, a, i, r), g in d.groupby(['k', 'a', 'i', 'rule']):
        rows.append({'k': k, 'a': a, 'i': i, 'rule': r,
                     'unique_weighted_distance': float(g.distance.mean()),
                     'occurrence_weighted_distance': float(np.average(g.distance, weights=g.occurrences)),
                     'occurrences': int(g.occurrences.sum()), 'unique_patterns': len(g)})
    rw = pd.DataFrame(rows)
    rw.to_csv(tdir/'sensitivity_occurrence_weighting.csv', index=False)

    comp = []
    for (k, a, i), g in rw.groupby(['k', 'a', 'i']):
        umin = g.unique_weighted_distance.min()
        omin = g.occurrence_weighted_distance.min()
        ub = set(g.loc[np.isclose(g.unique_weighted_distance, umin), 'rule'])
        ob = set(
            g.loc[np.isclose(g.occurrence_weighted_distance, omin), 'rule'])
        comp.append({'k': k, 'a': a, 'i': i, 'same_best_rule_set': ub == ob, 'overlapping_best_rule': bool(ub & ob),
                     'unique_best': ';'.join(sorted(ub)), 'occurrence_best': ';'.join(sorted(ob)),
                     'unique_best_distance': umin, 'occurrence_best_distance': omin})
    comp = pd.DataFrame(comp)
    comp.to_csv(tdir/'sensitivity_best_rule_comparison.csv', index=False)

    # Leave-one-publication-out stability of the best simple rule(s), using deduplicated structures.
    raw = pd.read_csv(args.data, sep='\t')
    assignment_path = tdir/'equation_canonical_assignments.csv'
    if not assignment_path.exists():
        print('No equation_canonical_assignments.csv; LOPO skipped.')
        return
    assn = pd.read_csv(assignment_path)
    assn['publication_id'] = assn['author'].astype(
        str)+'_'+assn['year'].astype(str)

    # Distance lookup for each canonical pattern and rule.
    lookup = dist[['k', 'a', 'i', 'canonical_pattern', 'rule', 'distance']]
    pubs = sorted(assn.publication_id.unique())
    lopo = []
    for (k, a, i), full in cs.groupby(['k', 'a', 'i']):
        full = full.iloc[0]
        full_best = {r for r in RULE_NAMES if np.isclose(
            full[r], full['best_of_8'])}
        class_assn = assn[(assn.k == k) & (assn.a == a) & (assn.i == i)]
        class_pubs = sorted(class_assn.publication_id.unique())
        for pub in class_pubs:
            remain = class_assn[class_assn.publication_id != pub]
            patterns = remain.canonical_pattern.drop_duplicates()
            if len(patterns) == 0:
                continue
            ld = lookup[(lookup.k == k) & (lookup.a == a) & (
                lookup.i == i) & (lookup.canonical_pattern.isin(patterns))]
            scores = ld.groupby('rule').distance.mean()
            best = scores.min()
            bestset = set(scores.index[np.isclose(scores.values, best)])
            # rank of the best full-data rule under fold, ties minimum rank.
            ordered = sorted(set(np.round(scores.values, 15)))
            full_scores = [scores[r] for r in full_best]
            best_full_score = min(full_scores)
            rank = 1+sum(x < best_full_score-1e-12 for x in ordered)
            lopo.append({'k': k, 'a': a, 'i': i, 'excluded_publication': pub, 'remaining_patterns': len(patterns),
                         'full_best_rules': ';'.join(sorted(full_best)), 'fold_best_rules': ';'.join(sorted(bestset)),
                         'full_best_still_best': bool(full_best & bestset), 'full_best_rank_among_8': rank})
    lopo = pd.DataFrame(lopo)
    lopo.to_csv(tdir/'sensitivity_leave_one_publication_out.csv', index=False)

    stability = []
    for (k, a, i), g in lopo.groupby(['k', 'a', 'i']):
        stability.append({'k': k, 'a': a, 'i': i, 'folds': len(g),
                          'rank1_fraction': float(g.full_best_still_best.mean()),
                          'median_rank': float(g.full_best_rank_among_8.median()),
                          'max_rank': int(g.full_best_rank_among_8.max())})
    pd.DataFrame(stability).to_csv(
        tdir/'sensitivity_lopo_stability_by_class.csv', index=False)

    print(
        f"Occurrence weighting: best-rule sets overlap in {comp.overlapping_best_rule.sum()}/{len(comp)} classes.")
    if len(lopo):
        print(
            f"LOPO: full-data best remains tied for best in {lopo.full_best_still_best.mean():.1%} of eligible folds.")


if __name__ == '__main__':
    main()
