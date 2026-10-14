from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def style():
    plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
                         'xtick.labelsize': 8.3, 'ytick.labelsize': 8.3, 'legend.fontsize': 8.2,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path('results'))
    args = ap.parse_args()
    style()
    t = args.results/'tables'
    f = args.results/'figures'
    s = pd.read_csv(t/'screening_summary.csv')
    u = pd.read_csv(t/'unique_canonical_biological_functions.csv')
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.7), constrained_layout=True)
    ax = axes[0, 0]
    ss = s.copy()
    ss = ss.sort_values('count')
    ax.barh(ss.category, ss['count'])
    for y, v in enumerate(ss['count']):
        ax.text(v+20, y, f'{int(v):,}', va='center', fontsize=8)
    ax.set_xlabel('Equations')
    ax.set_title('a  Function screening', loc='left', fontweight='bold')
    ax = axes[0, 1]
    ks = sorted(u.k.unique())
    data = [u.loc[u.k == k, 'output_bias'].to_numpy() for k in ks]
    ax.boxplot(data, tick_labels=ks, showfliers=False, patch_artist=True)
    ax.axhline(.5, color='0.6', ls='--', lw=.8)
    ax.set_xlabel('$k$')
    ax.set_ylabel('Output bias')
    ax.set_title('b  Output bias', loc='left', fontweight='bold')
    ax = axes[1, 0]
    data = [u.loc[u.k == k, 'normalized_nested_canalization_depth'].to_numpy()
            for k in ks]
    ax.boxplot(data, tick_labels=ks, showfliers=False, patch_artist=True)
    ax.set_xlabel('$k$')
    ax.set_ylabel('Normalized canalization depth')
    ax.set_title('c  Canalization', loc='left', fontweight='bold')
    ax = axes[1, 1]
    data = [u.loc[u.k == k, 'robustness'].to_numpy() for k in ks]
    ax.boxplot(data, tick_labels=ks, showfliers=False, patch_artist=True)
    ax.set_xlabel('$k$')
    ax.set_ylabel('Function robustness')
    ax.set_title('d  Single-input robustness', loc='left', fontweight='bold')
    fig.savefig(f/'dataset_and_function_properties.pdf', bbox_inches='tight')
    fig.savefig(f/'dataset_and_function_properties.png', bbox_inches='tight')
    plt.close(fig)

    c = pd.read_csv(t/'canonical_space_coverage_by_k.csv')
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    x = np.arange(len(c))
    width = .35
    ax.bar(x-width/2, c.observed, width, label='Observed canonical functions')
    ax.bar(x+width/2, c.possible, width, label='Possible canonical functions')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(c.k.astype(int))
    ax.set_xlabel('$k$')
    ax.set_ylabel('Number of functions (log scale)')
    for xx, r in zip(x, c.itertuples()):
        ax.text(xx, r.possible*1.15,
                f'{r.coverage_percent:.3g}%', ha='center', fontsize=7.5)
    ax.legend(frameon=False)
    ax.set_title('Observed biological logic occupies a progressively smaller part of function space',
                 loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(f/'canonical_space_coverage_enhanced.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
