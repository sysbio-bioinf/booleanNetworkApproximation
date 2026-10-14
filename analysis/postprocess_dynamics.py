from __future__ import annotations

from pathlib import Path
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from common import RULE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path('results'))
    args = ap.parse_args()
    tdir = args.results/'tables'
    fdir = args.results/'figures'
    d = pd.read_csv(tdir/'dynamics_model_rule_results.csv')

    # Original-model summary
    o = d.drop_duplicates('model_name').copy()
    original_summary = pd.DataFrame([{
        'models': len(o),
        'sum_state_spaces': int(sum(2 ** o.n_variables)),
        'min_variables': int(o.n_variables.min()),
        'median_variables': float(o.n_variables.median()),
        'max_variables': int(o.n_variables.max()),
        'total_original_attractors': int(o.original_attractors.sum()),
        'median_original_attractors': float(o.original_attractors.median()),
        'mean_original_attractors': float(o.original_attractors.mean()),
        'max_original_attractors': int(o.original_attractors.max()),
        'total_fixed_points': int(o.original_fixed_points.sum()),
        'total_cyclic_attractors': int(o.original_cyclic_attractors.sum()),
        'models_with_cyclic_attractors': int((o.original_cyclic_attractors > 0).sum()),
    }])
    original_summary.to_csv(
        tdir/'dynamics_original_model_summary.csv', index=False)

    # For each model, compare the set of rule(s) with minimum equation Hamming to best dynamics.
    rows = []
    for model, g in d.groupby('model_name'):
        hmin = g.mean_equation_hamming_all.min()
        hset = set(
            g.loc[np.isclose(g.mean_equation_hamming_all, hmin), 'rule'])
        smax = g.successor_agreement.max()
        sset = set(g.loc[np.isclose(g.successor_agreement, smax), 'rule'])
        amax = g.fraction_original_attractors_preserved.max()
        aset = set(
            g.loc[np.isclose(g.fraction_original_attractors_preserved, amax), 'rule'])
        tvmin = g.basin_total_variation.min()
        tvset = set(g.loc[np.isclose(g.basin_total_variation, tvmin), 'rule'])
        samax = g.same_attractor_state_fraction.max()
        saset = set(
            g.loc[np.isclose(g.same_attractor_state_fraction, samax), 'rule'])
        rows.append({
            'model_name': model,
            'n_variables': int(g.n_variables.iloc[0]),
            'hamming_best_rules': ';'.join(sorted(hset)),
            'successor_best_rules': ';'.join(sorted(sset)),
            'attractor_best_rules': ';'.join(sorted(aset)),
            'basin_best_rules': ';'.join(sorted(tvset)),
            'same_attractor_state_best_rules': ';'.join(sorted(saset)),
            'hamming_best_matches_successor_best': bool(hset & sset),
            'hamming_best_matches_attractor_best': bool(hset & aset),
            'hamming_best_matches_basin_best': bool(hset & tvset),
            'hamming_best_matches_same_attractor_state_best': bool(hset & saset),
            'best_fraction_original_attractors_preserved': float(amax),
            'best_successor_agreement': float(smax),
            'best_same_attractor_state_fraction': float(samax),
        })
    m = pd.DataFrame(rows)
    m.to_csv(tdir/'dynamics_model_best_rule_comparison.csv', index=False)
    summary = pd.DataFrame([{
        'models': len(m),
        'hamming_best_matches_successor_best': int(m.hamming_best_matches_successor_best.sum()),
        'hamming_best_matches_attractor_best': int(m.hamming_best_matches_attractor_best.sum()),
        'hamming_best_matches_basin_best': int(m.hamming_best_matches_basin_best.sum()),
        'hamming_best_matches_same_attractor_state_best': int(m.hamming_best_matches_same_attractor_state_best.sum()),
        'models_with_complete_attractor_preservation_by_at_least_one_rule': int(np.isclose(m.best_fraction_original_attractors_preserved, 1).sum()),
        'median_best_attractor_preservation': float(m.best_fraction_original_attractors_preserved.median()),
        'mean_best_attractor_preservation': float(m.best_fraction_original_attractors_preserved.mean()),
    }])
    summary.to_csv(tdir/'dynamics_best_rule_summary.csv', index=False)

    # Predictors of dynamical change.
    predictors = ['mean_equation_hamming_all',
                  'fraction_equations_changed', 'n_variables', 'n_translated_equations']
    outcomes = ['successor_agreement', 'fraction_original_attractors_preserved',
                'same_attractor_state_fraction', 'basin_total_variation', 'basin_weighted_nearest_attractor_distance']
    rows = []
    for pred in predictors:
        for out in outcomes:
            res = spearmanr(d[pred], d[out], nan_policy='omit')
            rows.append({'predictor': pred, 'outcome': out, 'spearman_rho': float(
                res.statistic), 'p_value': float(res.pvalue), 'N': len(d)})
    pd.DataFrame(rows).to_csv(
        tdir/'dynamics_predictor_correlations.csv', index=False)

    # Counts of exact preservation per rule.
    rows = []
    for r, g in d.groupby('rule', sort=False):
        rows.append({
            'rule': r,
            'models': len(g),
            'models_with_any_exact_attractor_preserved': int((g.exact_common_attractors > 0).sum()),
            'models_with_all_original_attractors_preserved': int(np.isclose(g.fraction_original_attractors_preserved, 1).sum()),
            'models_with_identical_transition_map': int(np.isclose(g.successor_agreement, 1).sum()),
            'median_fraction_original_attractors_preserved': float(g.fraction_original_attractors_preserved.median()),
            'median_same_attractor_state_fraction': float(g.same_attractor_state_fraction.median()),
        })
    pd.DataFrame(rows).to_csv(
        tdir/'dynamics_exact_preservation_counts.csv', index=False)

    # Model-level heatmap of attractor preservation, sorted by model size.
    order = o.sort_values(['n_variables', 'model_name']).model_name.tolist()
    piv = d.pivot(index='model_name', columns='rule',
                  values='fraction_original_attractors_preserved').loc[order, RULE_NAMES]
    fig, ax = plt.subplots(figsize=(7.2, 10.5))
    im = ax.imshow(piv.to_numpy(), aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels(RULE_NAMES, rotation=45, ha='right')
    ax.set_yticks(np.arange(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=6)
    ax.set_xlabel('Permutation-invariant translation')
    ax.set_ylabel('Model')
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Fraction of original attractors preserved')
    fig.tight_layout()
    fig.savefig(fdir/'dynamics_attractor_preservation_heatmap.pdf',
                bbox_inches='tight')
    plt.close(fig)

    # Best attainable among eight by model versus size.
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.scatter(m.n_variables, m.best_fraction_original_attractors_preserved, s=18)
    ax.set_xlabel('Model variables')
    ax.set_ylabel('Best attractor preservation among eight rules')
    fig.tight_layout()
    fig.savefig(
        fdir/'dynamics_best_attractor_preservation_by_size.pdf', bbox_inches='tight')
    plt.close(fig)

    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
