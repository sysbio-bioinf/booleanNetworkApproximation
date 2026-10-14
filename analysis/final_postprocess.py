from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr
from common import RULE_NAMES

RID = {r: f'T{j+1}' for j, r in enumerate(RULE_NAMES)}
DISPLAY = RULE_NAMES+['T_class', 'T_occ']
DISPLAY_ID = {**RID, 'T_class': r'$T_{class}$', 'T_occ': r'$T_{occ}$'}


def style():
    plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
                         'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.2,
                         'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 130, 'savefig.dpi': 300})


def colors():
    cm = plt.get_cmap('tab10')
    c = {r: cm(j) for j, r in enumerate(RULE_NAMES)}
    c['T_class'] = '0.25'
    c['T_occ'] = '0.55'
    return c


def paired_tests(d, tdir):
    comps = []
    pairs = [('T_class', 'A|C&I|'), ('T_occ', 'A|C&I|'), ('T_occ', 'T_class')]
    metrics = [
        ('mean_equation_hamming_all', 'lower'), ('successor_agreement', 'higher'),
        ('fraction_original_attractors_preserved',
         'higher'), ('same_attractor_state_fraction', 'higher'),
        ('dp_preservation', 'higher'), ('dp_non_novelty',
                                        'higher'), ('dp_overall', 'higher'),
        ('dp_basin_weighted_overall', 'higher'), ('basin_total_variation', 'lower'),
        ('delta_transition_robustness', 'two-sided')]
    for a, b in pairs:
        ga = d[d.rule == a].set_index('model_name')
        gb = d[d.rule == b].set_index('model_name')
        idx = ga.index.intersection(gb.index)
        for m, direction in metrics:
            diff = (ga.loc[idx, m]-gb.loc[idx, m]).astype(float).to_numpy()
            res = wilcoxon(diff, zero_method='wilcox',
                           alternative='two-sided') if np.any(~np.isclose(diff, 0)) else None
            comps.append({'variant_a': a, 'variant_b': b, 'metric': m, 'models': len(idx), 'mean_difference_a_minus_b': float(np.mean(diff)),
                          'median_difference_a_minus_b': float(np.median(diff)), 'wilcoxon_p': float(res.pvalue) if res else 1.0})
    pd.DataFrame(comps).to_csv(
        tdir/'dynamics_class_variant_paired_tests.csv', index=False)


def dynamics_overview(d, fdir):
    c = colors()
    order = DISPLAY
    metrics = [('successor_agreement', 'State-transition agreement'),
               ('fraction_original_attractors_preserved',
                'Exact original-attractor preservation'),
               ('dp_overall', 'DP attractor-set similarity'),
               ('delta_transition_robustness', 'Change in transition robustness')]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), constrained_layout=True)
    for ax, (m, label) in zip(axes.flat, metrics):
        data = [d.loc[d.rule == r, m].dropna().to_numpy(float) for r in order]
        bp = ax.boxplot(data, positions=np.arange(len(order)), widths=.62, patch_artist=True, showfliers=False,
                        medianprops={'color': 'black', 'linewidth': 1.1}, whiskerprops={'color': '0.45'}, capprops={'color': '0.45'})
        for box, r in zip(bp['boxes'], order):
            box.set_facecolor(c[r])
            box.set_alpha(.72)
        # small jittered points
        for x, (r, vals) in enumerate(zip(order, data)):
            if len(vals):
                jit = np.linspace(-.16, .16, len(vals))
                ax.scatter(x+jit, vals, s=5, color=c[r], alpha=.34, zorder=2)
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels([DISPLAY_ID[r]
                           for r in order], rotation=30, ha='right')
        ax.set_ylabel(label)
        if m == 'delta_transition_robustness':
            ax.axhline(0, color='0.45', lw=.8, ls='--')
        ax.set_title(label, loc='left', fontweight='bold')
    fig.savefig(fdir/'dynamics_overview_enhanced.pdf', bbox_inches='tight')
    fig.savefig(fdir/'dynamics_overview_enhanced.png', bbox_inches='tight')
    plt.close(fig)


def dp_direction_plot(d, fdir):
    order = DISPLAY
    c = colors()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for r in order:
        g = d[d.rule == r]
        ax.scatter(g.dp_preservation, g.dp_non_novelty, s=15,
                   alpha=.32, color=c[r], label=DISPLAY_ID[r])
        ax.scatter([g.dp_preservation.mean()], [g.dp_non_novelty.mean()],
                   s=70, color=c[r], edgecolor='black', linewidth=.5)
    ax.plot([0, 1], [0, 1], ls='--', lw=.8, color='0.55')
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Original → translated DP preservation')
    ax.set_ylabel('Translated → original DP non-novelty')
    ax.set_title('Bidirectional attractor-set similarity',
                 loc='left', fontweight='bold')
    ax.legend(frameon=False, ncol=2, loc='lower left')
    fig.tight_layout()
    fig.savefig(fdir/'dynamics_dp_bidirectional.pdf', bbox_inches='tight')
    plt.close(fig)


def hamming_dp_plot(d, fdir):
    fixed = d[d.rule.isin(RULE_NAMES)].copy()
    c = colors()
    fig, ax = plt.subplots(figsize=(5.8, 4.5))
    for r in RULE_NAMES:
        g = fixed[fixed.rule == r]
        ax.scatter(g.mean_equation_hamming_all, g.dp_overall,
                   s=15, alpha=.45, color=c[r], label=RID[r])
    rho, p = spearmanr(fixed.mean_equation_hamming_all, fixed.dp_overall)
    ax.set_xlabel('Mean equation-level normalized Hamming distance')
    ax.set_ylabel('DP attractor-set similarity')
    ax.set_title(
        rf'Local error versus attractor similarity ($\rho={rho:.2f}$)', loc='left', fontweight='bold')
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(fdir/'dynamics_hamming_vs_dp_similarity.pdf',
                bbox_inches='tight')
    plt.close(fig)


def robustness_plot(d, tests, fdir):
    c = colors()
    order = RULE_NAMES
    positions = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    data = [d.loc[d.rule == r, 'delta_transition_robustness'].dropna().to_numpy(float)
            for r in order]
    bp = ax.boxplot(data, positions=positions, patch_artist=True, showfliers=False, widths=.62,
                    medianprops={'color': 'black', 'linewidth': 1.1},
                    whiskerprops={'color': '0.45', 'linewidth': .9},
                    capprops={'color': '0.45', 'linewidth': .9}, boxprops={'linewidth': .9})
    for box, r in zip(bp['boxes'], order):
        box.set_facecolor(c[r])
        box.set_alpha(.75)
    for x, (r, vals) in enumerate(zip(order, data)):
        if len(vals):
            ax.scatter(x+np.linspace(-.14, .14, len(vals)), vals, s=7,
                       color=c[r], alpha=.35, edgecolors='none', zorder=3)
    ax.axhline(0, color='0.35', ls='--', lw=.9, zorder=1)
    ax.set_xticks(positions)
    ax.set_xticklabels([RID[r] for r in order])
    ax.set_ylabel('Translated robustness − original robustness')
    ax.set_xlabel('Translation rule')
    ax.set_title('Change in transition robustness across translation rules',
                 loc='left', fontweight='bold')
    all_values = np.concatenate([vals for vals in data if len(vals)])
    ymin = float(np.min(all_values))
    ymax = float(np.max(all_values))
    yrange = max(ymax-ymin, .01)
    annotation_y = ymax+.08*yrange
    for x, r in enumerate(order):
        q = tests[tests.rule == r]
        label = '' if q.empty else (
            '*' if float(q.iloc[0].holm_p) < .05 else 'n.s.')
        ax.text(x, annotation_y, label, ha='center', va='bottom', fontsize=8)
    ax.set_ylim(ymin-.08*yrange, ymax+.22*yrange)
    fig.tight_layout()
    fig.savefig(fdir/'dynamics_robustness_by_rule.pdf', bbox_inches='tight')
    fig.savefig(fdir/'dynamics_robustness_by_rule.png', bbox_inches='tight')
    plt.close(fig)


def model_heatmap(d, fdir):
    order_models = (d.drop_duplicates('model_name').sort_values(
        ['n_variables', 'model_name']).model_name.tolist())
    cols = DISPLAY
    piv = d.pivot(index='model_name', columns='rule',
                  values='dp_overall').loc[order_models, cols]
    fig, ax = plt.subplots(figsize=(7.6, 10.4))
    im = ax.imshow(piv.to_numpy(), aspect='auto', vmin=0, vmax=1, cmap='magma')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([DISPLAY_ID[r] for r in cols], rotation=35, ha='right')
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=6.2)
    ax.set_xlabel('Translation')
    ax.set_ylabel('Model')
    cb = fig.colorbar(im, ax=ax, pad=.015)
    cb.set_label('DP attractor-set similarity')
    ax.set_title('Attractor-set similarity across exact model enumerations',
                 loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(fdir/'dynamics_dp_similarity_heatmap.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path('results'))
    args = ap.parse_args()
    tdir = args.results/'tables'
    fdir = args.results/'figures'
    style()
    d = pd.read_csv(tdir/'dynamics_all_variants_enhanced.csv')
    tests = pd.read_csv(tdir/'dynamics_robustness_tests.csv')
    paired_tests(d, tdir)
    dynamics_overview(d, fdir)
    dp_direction_plot(d, fdir)
    hamming_dp_plot(d, fdir)
    robustness_plot(d, tests, fdir)
    model_heatmap(d, fdir)


if __name__ == '__main__':
    main()
