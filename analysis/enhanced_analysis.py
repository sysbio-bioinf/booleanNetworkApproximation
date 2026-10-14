from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from common import RULE_NAMES

RULE_ID = {r: f"T{j+1}" for j, r in enumerate(RULE_NAMES)}
RULE_EXPR = {
    "A|C|I|": r"$T_1: A_{\lor}\vee I_{\lor}$",
    "A|C|I&": r"$T_2: A_{\lor}\vee I_{\land}$",
    "A|C&I|": r"$T_3: A_{\lor}\wedge I_{\lor}$",
    "A|C&I&": r"$T_4: A_{\lor}\wedge I_{\land}$",
    "A&C|I|": r"$T_5: A_{\land}\vee I_{\lor}$",
    "A&C|I&": r"$T_6: A_{\land}\vee I_{\land}$",
    "A&C&I|": r"$T_7: A_{\land}\wedge I_{\lor}$",
    "A&C&I&": r"$T_8: A_{\land}\wedge I_{\land}$",
}


def setup_style():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    })


def rule_colors():
    cmap = plt.get_cmap("tab10")
    return {r: cmap(j) for j, r in enumerate(RULE_NAMES)}


def add_rule_ids(cs: pd.DataFrame) -> pd.DataFrame:
    x = cs.copy()
    x["best_rule_ids"] = x["best_rules"].apply(
        lambda s: "/".join(RULE_ID[r]
                           for r in str(s).split(";") if r in RULE_ID)
    )
    return x


def make_rule_definition_table(tdir: Path):
    rows = []
    for j, r in enumerate(RULE_NAMES, start=1):
        rows.append({"rule_id": f"T{j}", "legacy_label": r,
                    "display_expression": RULE_EXPR[r]})
    pd.DataFrame(rows).to_csv(tdir/"rule_definitions.csv", index=False)


def class_winner_map(cs: pd.DataFrame, comp: pd.DataFrame, fdir: Path):
    colors = rule_colors()
    ks = sorted(cs.k.unique())
    maxa = int(cs.k.max())
    fig, axes = plt.subplots(2, 1, figsize=(
        8.1, 7.1), sharex=True, constrained_layout=True)
    panels = [("Distinct canonical structures", cs, "best_rules"),
              ("Observed equation frequencies", comp, "occurrence_best")]
    for ax, (title, df, col) in zip(axes, panels):
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlim(-0.5, maxa+0.5)
        ax.set_ylim(max(ks)+0.5, min(ks)-0.5)
        ax.set_yticks(ks)
        ax.set_ylabel("Total regulators, $k$")
        for _, row in df.iterrows():
            k, a, i = int(row.k), int(row.a), int(row.i)
            best = [b for b in str(row[col]).split(';') if b in RULE_ID]
            ids = [RULE_ID[b] for b in best]
            # Solid rule color for unique winners; light neutral cell for ties.
            if len(best) == 1:
                face = colors[best[0]]
                alpha = .88
                txtc = 'white'
            else:
                face = (0.93, 0.93, 0.93, 1)
                alpha = 1
                txtc = 'black'
            rect = plt.Rectangle(
                (a-.45, k-.36), .9, .72, facecolor=face, edgecolor='0.65', lw=.55, alpha=alpha)
            ax.add_patch(rect)

            # In single-polarity classes the missing clause is removed.  Several
            # rule IDs are therefore the same instantiated Boolean function;
            bestset = set(best)
            if a == 0:
                i_or = {'A|C|I|', 'A|C&I|', 'A&C|I|', 'A&C&I|'}
                i_and = {'A|C|I&', 'A|C&I&', 'A&C|I&', 'A&C&I&'}
                if bestset == i_or:
                    label = 'I-OR'
                elif bestset == i_and:
                    label = 'I-AND'
                elif bestset == i_or | i_and:
                    label = 'I: OR/AND'
                else:
                    label = "/".join(ids)
            elif i == 0:
                a_or = {'A|C|I|', 'A|C|I&', 'A|C&I|', 'A|C&I&'}
                a_and = {'A&C|I|', 'A&C|I&', 'A&C&I|', 'A&C&I&'}
                if bestset == a_or:
                    label = 'A-OR'
                elif bestset == a_and:
                    label = 'A-AND'
                elif bestset == a_or | a_and:
                    label = 'A: OR/AND'
                else:
                    label = "/".join(ids)
            else:
                label = 'T1-T8' if len(ids) == 8 else "/".join(ids)
            ax.text(a, k, label, ha='center', va='center', fontsize=6.6,
                    color=txtc, fontweight='bold' if len(best) == 1 else 'normal', linespacing=.9)
        # indicate cells that are not represented in biological data
        for k in ks:
            observed = set(int(x) for x in df.loc[df.k == k, 'a'])
            for a in range(k+1):
                if a not in observed:
                    ax.text(a, k, "·", ha='center', va='center',
                            color='0.75', fontsize=10)
    axes[-1].set_xticks(range(maxa+1))
    axes[-1].set_xlabel("Number of activators, $a$  (inhibitors $i=k-a$)")
    legend_labels = {
        "A|C|I|": r"$T_1:\ A_{\mathrm{OR}}\vee I_{\mathrm{OR}}$",
        "A|C|I&": r"$T_2:\ A_{\mathrm{OR}}\vee I_{\mathrm{AND}}$",
        "A|C&I|": r"$T_3:\ A_{\mathrm{OR}}\wedge I_{\mathrm{OR}}$",
        "A|C&I&": r"$T_4:\ A_{\mathrm{OR}}\wedge I_{\mathrm{AND}}$",
        "A&C|I|": r"$T_5:\ A_{\mathrm{AND}}\vee I_{\mathrm{OR}}$",
        "A&C|I&": r"$T_6:\ A_{\mathrm{AND}}\vee I_{\mathrm{AND}}$",
        "A&C&I|": r"$T_7:\ A_{\mathrm{AND}}\wedge I_{\mathrm{OR}}$",
        "A&C&I&": r"$T_8:\ A_{\mathrm{AND}}\wedge I_{\mathrm{AND}}$",
    }
    legend = [Patch(facecolor=colors[r], label=legend_labels[r])
              for r in RULE_NAMES]
    legend.append(Patch(facecolor='0.93', edgecolor='0.65',
                  label='tie; single-polarity cells show OR/AND boundary translation'))
    fig.legend(handles=legend, ncol=4, loc='lower center',
               bbox_to_anchor=(0.5, -0.10), frameon=False)
    fig.savefig(fdir/'class_best_rule_map.pdf', bbox_inches='tight')
    fig.savefig(fdir/'class_best_rule_map.png', bbox_inches='tight')
    plt.close(fig)


def occurrence_weighting_plot(rw: pd.DataFrame, fdir: Path, tdir: Path):
    # Overall score of a fixed rule with either unique canonical functions or observed equation occurrences as units.
    rows = []
    for r, g in rw.groupby('rule', sort=False):
        unique_score = np.average(
            g.unique_weighted_distance, weights=g.unique_patterns)
        occ_score = np.average(
            g.occurrence_weighted_distance, weights=g.occurrences)
        rows.append(
            {'rule': r, 'rule_id': RULE_ID[r], 'unique_structure_weighted': unique_score, 'occurrence_weighted': occ_score})
    agg = pd.DataFrame(rows).sort_values(
        'rule_id', key=lambda s: s.str.extract('(\\d+)')[0].astype(int))
    agg.to_csv(tdir/'occurrence_weighting_overall_by_rule.csv', index=False)

    x = np.arange(len(agg))
    width = .36
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x-width/2, agg.unique_structure_weighted,
           width, label='Distinct structures')
    ax.bar(x+width/2, agg.occurrence_weighted,
           width, label='Observed occurrences')
    ax.set_xticks(x)
    ax.set_xticklabels(agg.rule_id)
    ax.set_ylabel('Mean normalized Hamming distance')
    ax.set_xlabel('Permutation-invariant translation')
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(0, max(agg.unique_structure_weighted.max(),
                agg.occurrence_weighted.max())*1.12)
    fig.tight_layout()
    fig.savefig(fdir/'deduplicated_vs_occurrence_weighting.pdf',
                bbox_inches='tight')
    plt.close(fig)


def composition_summary(cs: pd.DataFrame, comp: pd.DataFrame, tdir: Path):
    rows = []
    for weighting, df, col in [('deduplicated', cs, 'best_rules'), ('occurrence', comp, 'occurrence_best')]:
        for category, mask in [
            ('mixed', (df.a > 0) & (df.i > 0)),
            ('activator_only', df.i == 0),
            ('inhibitor_only', df.a == 0),
        ]:
            sub = df[mask]
            for r in RULE_NAMES:
                among = sub[col].astype(str).str.split(
                    ';').apply(lambda z: r in z).sum()
                unique = (sub[col].astype(str) == r).sum()
                frac = sum((1/len(z) if r in z else 0)
                           for z in sub[col].astype(str).str.split(';'))
                rows.append({'weighting': weighting, 'composition': category, 'classes': len(sub), 'rule': r, 'rule_id': RULE_ID[r],
                             'classes_rule_among_best': int(among), 'classes_unique_winner': int(unique), 'fractional_wins': float(frac)})
    pd.DataFrame(rows).to_csv(
        tdir/'rule_winners_by_composition.csv', index=False)

    # by k, mixed classes only
    rows = []
    for k, g in cs[(cs.a > 0) & (cs.i > 0)].groupby('k'):
        for r in RULE_NAMES:
            rows.append({'k': int(k), 'rule': r, 'rule_id': RULE_ID[r], 'mixed_classes': len(g),
                         'among_best': int(g.best_rules.astype(str).str.split(';').apply(lambda z: r in z).sum()),
                         'unique_winner': int((g.best_rules.astype(str) == r).sum())})
    pd.DataFrame(rows).to_csv(tdir/'rule_winners_by_k_mixed.csv', index=False)


def rule_distance_heatmap(cs: pd.DataFrame, fdir: Path):
    sub = cs[cs.k <= 10].copy()
    mat = sub[RULE_NAMES].to_numpy(float)
    labels = [f"({int(r.k)},{int(r.a)},{int(r.i)})" for _, r in sub.iterrows()]
    fig, ax = plt.subplots(figsize=(8.0, 10.2))
    im = ax.imshow(mat, aspect='auto', cmap='viridis_r')
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"T{i}" for i in range(1, 9)])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel('Permutation-invariant translation')
    ax.set_ylabel('Class $(k,a,i)$')
    for y, (_, row) in enumerate(sub.iterrows()):
        best = set(str(row.best_rules).split(';'))
        for x, r in enumerate(RULE_NAMES):
            if r in best:
                ax.text(x, y, '★', ha='center', va='center', fontsize=7.3,
                        color='white' if mat[y, x] > .22 else 'black')
    c = fig.colorbar(im, ax=ax, pad=.015)
    c.set_label('Mean normalized Hamming distance')
    ax.set_title('Class-specific translation error; stars mark class minima',
                 loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(fdir/'rule_distance_heatmap_enhanced.pdf', bbox_inches='tight')
    plt.close(fig)


def _format_winners(best_rules, a, i):
    """Format best-rule labels while respecting single-polarity semantics."""
    best = [b.strip()
            for b in str(best_rules).split(';') if b.strip() in RULE_ID]
    bestset = set(best)
    a = int(a)
    i = int(i)

    if a == 0:
        i_or = {'A|C|I|', 'A|C&I|', 'A&C|I|', 'A&C&I|'}
        i_and = {'A|C|I&', 'A|C&I&', 'A&C|I&', 'A&C&I&'}
        if bestset == i_or:
            return r'$I_{\vee}$'
        if bestset == i_and:
            return r'$I_{\wedge}$'
        if bestset == i_or | i_and:
            return r'$I_{\vee/\wedge}$'

    if i == 0:
        a_or = {'A|C|I|', 'A|C|I&', 'A|C&I|', 'A|C&I&'}
        a_and = {'A&C|I|', 'A&C|I&', 'A&C&I|', 'A&C&I&'}
        if bestset == a_or:
            return r'$A_{\vee}$'
        if bestset == a_and:
            return r'$A_{\wedge}$'
        if bestset == a_or | a_and:
            return r'$A_{\vee/\wedge}$'

    ids = [RULE_ID[b] for b in best]
    if len(ids) == 8:
        return 'T1 - T8'
    return '/'.join(ids)


def load_exhaustive_distances(zip_path: Path):
    """
    Load the candidate-level normalized Hamming-distance distributions
    stored in data/all_distances.zip.

    Returns
    -------
    dict
        Mapping (k, a, i) -> numpy array of normalized distances.
    """
    zip_path = Path(zip_path)
    distributions = {}

    with zipfile.ZipFile(zip_path, 'r') as z:
        for filename in z.namelist():
            if not filename.endswith('.txt'):
                continue

            match = re.search(
                r'all_patterns_k(\d+)_a(\d+)_i(\d+)\.txt$',
                filename,
            )
            if match is None:
                continue

            k, a, i = map(int, match.groups())
            with z.open(filename) as f:
                df = pd.read_csv(
                    f,
                    sep='\t',
                    usecols=['normalized_distance'],
                )

            distributions[(k, a, i)] = (
                df['normalized_distance']
                .dropna()
                .to_numpy(dtype=float)
            )

    return distributions


def exhaustive_plot_updated(
    cs: pd.DataFrame,
    exhaustive_zip: Path,
    fdir: Path,
):
    """
    Show, for every exhaustively analysed (k,a,i) class:

      - exhaustive candidate-distance distribution
      - theoretical lower bound
      - exhaustive admissible optimum
      - best simple translation
      - exact numerical values in a right-hand table

    Output
    ------
    benchmark_comparison_with_winners.pdf
    benchmark_comparison_with_winners.png (600 dpi)
    """

    # ==============================================================
    # ALL VISUAL SETTINGS
    # ==============================================================

    # --- Colors ----------------------------------------------------
    COLOR_BACKGROUND = '#FFFFFF'

    COLOR_CYAN_FILL = '#BBE2E5'
    COLOR_CYAN_EDGE = '#3A7E87'

    COLOR_ORANGE_FILL = '#FBE7CF'
    COLOR_ORANGE_EDGE = '#E5A73B'

    COLOR_TEXT = '#000000'
    COLOR_TEXT_SECONDARY = '#3A7E87'

    COLOR_ROW_BAND = '#F4FBFC'
    COLOR_GRID = '#D9ECEE'
    COLOR_SEPARATOR = '#9FC8CC'

    COLOR_SPINE_LEFT = '#7FACE0'
    COLOR_SPINE_BOTTOM = '#3A7E87'

    COLOR_VIOLIN_FILL = COLOR_CYAN_FILL
    COLOR_VIOLIN_EDGE = COLOR_CYAN_EDGE
    COLOR_RANGE = COLOR_CYAN_EDGE

    COLOR_THEORY = COLOR_TEXT
    COLOR_EXHAUSTIVE_FACE = COLOR_BACKGROUND
    COLOR_EXHAUSTIVE_EDGE = COLOR_CYAN_EDGE
    COLOR_SIMPLE_FACE = COLOR_ORANGE_FILL
    COLOR_SIMPLE_EDGE = COLOR_ORANGE_EDGE

    COLOR_TABLE_HEADER = COLOR_TEXT_SECONDARY
    COLOR_TABLE_RULE = COLOR_TEXT_SECONDARY
    COLOR_TABLE_VALUE = COLOR_TEXT

    # --- Figure geometry ------------------------------------------
    FIGURE_WIDTH = 13.0
    ROW_HEIGHT = 0.34
    FIGURE_EXTRA_HEIGHT = 1.9
    FIGURE_MIN_HEIGHT = 6.0

    SUBPLOT_LEFT = 0.12
    SUBPLOT_RIGHT = 0.62
    SUBPLOT_TOP = 0.90
    SUBPLOT_BOTTOM = 0.10

    # --- Violin sizes ---------------------------------------------
    VIOLIN_WIDTH = 0.64
    VIOLIN_ALPHA = 0.78
    VIOLIN_EDGE_WIDTH = 0.80
    VIOLIN_KDE_POINTS = 120
    RANGE_LINE_WIDTH = 0.70
    MAX_VIOLIN_SAMPLE = 30000

    # --- Actual benchmark markers: -------------
    MARKER_SIZE = 1.0
    THEORY_LINE_WIDTH = 0.40
    EXHAUSTIVE_EDGE_WIDTH = 0.30
    SIMPLE_EDGE_WIDTH = 0.30

    # --- Legend marker sizes --------------------------------------
    LEGEND_THEORY_SIZE = 8.0
    LEGEND_THEORY_WIDTH = 1.5
    LEGEND_EXHAUSTIVE_SIZE = 5.0
    LEGEND_SIMPLE_SIZE = 5.0

    # --- Font sizes ------------------------------------------------
    FONT_TITLE = 13.5
    FONT_SUBTITLE = 9.2
    FONT_AXIS_LABEL = 10.5
    FONT_X_TICK = 8.5
    FONT_Y_TICK = 8.4
    FONT_TABLE_HEADER = 8.3
    FONT_TABLE_RULE = 8.2
    FONT_TABLE_VALUE = 8.0
    FONT_LEGEND = 8.3

    # --- Line widths ----------------------------------------------
    GRID_LINE_WIDTH = 0.8
    SEPARATOR_LINE_WIDTH = 0.8

    # --- Numerical table positions -------------------------------
    TABLE_X_RULE = 1.035
    TABLE_X_SIMPLE = 1.235
    TABLE_X_THEORY = 1.365
    TABLE_X_EXHAUSTIVE = 1.495
    TABLE_HEADER_Y = -0.88
    SEPARATOR_X = 1.015

    # --- Axis padding ---------------------------------------------
    X_PADDING_LEFT = 0.03
    X_PADDING_RIGHT = 0.04
    AXIS_LABEL_PAD = 8
    Y_TICK_PAD = 6
    TITLE_PAD = 23

    # --- Legend layout --------------------------------------------
    LEGEND_NCOL = 4
    LEGEND_X = 1.0
    LEGEND_Y = 1.105
    LEGEND_HANDLE_TEXT_PAD = 0.4
    LEGEND_COLUMN_SPACING = 1.1

    # --- Output ----------------------------------------------------
    PNG_DPI = 600
    OUTPUT_BASENAME = 'benchmark_comparison_with_winners'

    # ==============================================================
    # DATA
    # ==============================================================
    distributions = load_exhaustive_distances(exhaustive_zip)

    sub = cs.loc[cs['exhaustive_min'].notna()].copy()
    if sub.empty:
        return
    sub = sub.reset_index(drop=True)

    labels = [
        rf'$({int(r.k)},{int(r.a)},{int(r.i)})$'
        for r in sub.itertuples()
    ]
    winner_labels = [
        _format_winners(r.best_rules, r.a, r.i)
        for r in sub.itertuples()
    ]

    y = np.arange(len(sub))
    theory = sub['theory'].to_numpy(float)
    exhaustive = sub['exhaustive_min'].to_numpy(float)
    simple = sub['best_of_8'].to_numpy(float)

    # ==============================================================
    # FIGURE
    # ==============================================================
    fig_h = max(FIGURE_MIN_HEIGHT, ROW_HEIGHT * len(sub) + FIGURE_EXTRA_HEIGHT)
    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH, fig_h),
        facecolor=COLOR_BACKGROUND,
    )
    ax.set_facecolor(COLOR_BACKGROUND)

    for j in range(len(sub)):
        if j % 2 == 0:
            ax.axhspan(
                j - 0.5,
                j + 0.5,
                color=COLOR_ROW_BAND,
                zorder=0,
            )

    # ==============================================================
    # EXHAUSTIVE DISTRIBUTIONS
    # ==============================================================
    distribution_min = np.inf
    distribution_max = -np.inf

    for yy, r in enumerate(sub.itertuples()):
        key = (int(r.k), int(r.a), int(r.i))
        vals = distributions.get(key, np.array([], dtype=float))
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]

        if len(vals) == 0:
            continue

        distribution_min = min(distribution_min, float(np.min(vals)))
        distribution_max = max(distribution_max, float(np.max(vals)))

        if len(vals) > MAX_VIOLIN_SAMPLE:
            seed = 10000 * int(r.k) + 100 * int(r.a) + int(r.i)
            rng = np.random.default_rng(seed)
            vals_plot = rng.choice(
                vals,
                size=MAX_VIOLIN_SAMPLE,
                replace=False,
            )
        else:
            vals_plot = vals

        vp = ax.violinplot(
            [vals_plot],
            positions=[yy],
            vert=False,
            widths=VIOLIN_WIDTH,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            points=VIOLIN_KDE_POINTS,
        )

        body = vp['bodies'][0]
        body.set_facecolor(COLOR_VIOLIN_FILL)
        body.set_edgecolor(COLOR_VIOLIN_EDGE)
        body.set_linewidth(VIOLIN_EDGE_WIDTH)
        body.set_alpha(VIOLIN_ALPHA)
        body.set_zorder(1)

        ax.hlines(
            yy,
            np.min(vals),
            np.max(vals),
            color=COLOR_RANGE,
            linewidth=RANGE_LINE_WIDTH,
            zorder=2,
        )

    # ==============================================================
    # BENCHMARK MARKERS
    # ==============================================================
    ax.scatter(
        theory,
        y,
        s=MARKER_SIZE,
        marker='|',
        color=COLOR_THEORY,
        linewidths=THEORY_LINE_WIDTH,
        zorder=5,
    )

    ax.scatter(
        exhaustive,
        y,
        s=MARKER_SIZE,
        marker='o',
        facecolor=COLOR_EXHAUSTIVE_FACE,
        edgecolor=COLOR_EXHAUSTIVE_EDGE,
        linewidth=EXHAUSTIVE_EDGE_WIDTH,
        zorder=6,
    )

    ax.scatter(
        simple,
        y,
        s=MARKER_SIZE,
        marker='D',
        facecolor=COLOR_SIMPLE_FACE,
        edgecolor=COLOR_SIMPLE_EDGE,
        linewidth=SIMPLE_EDGE_WIDTH,
        zorder=7,
    )

    # ==============================================================
    # RIGHT-HAND NUMERICAL TABLE
    # ==============================================================
    ax.plot(
        [SEPARATOR_X, SEPARATOR_X],
        [0, 1],
        transform=ax.transAxes,
        color=COLOR_SEPARATOR,
        linewidth=SEPARATOR_LINE_WIDTH,
        clip_on=False,
        zorder=0,
    )

    ax.text(
        TABLE_X_RULE,
        TABLE_HEADER_Y,
        'best rule',
        transform=ax.get_yaxis_transform(),
        ha='left',
        va='bottom',
        fontsize=FONT_TABLE_HEADER,
        fontweight='semibold',
        color=COLOR_TABLE_HEADER,
        clip_on=False,
    )
    ax.text(
        TABLE_X_SIMPLE,
        TABLE_HEADER_Y,
        r'$D^{\mathrm{simple}}$',
        transform=ax.get_yaxis_transform(),
        ha='right',
        va='bottom',
        fontsize=FONT_TABLE_HEADER,
        fontweight='semibold',
        color=COLOR_TABLE_HEADER,
        clip_on=False,
    )
    ax.text(
        TABLE_X_THEORY,
        TABLE_HEADER_Y,
        r'$D^{\mathrm{th}}$',
        transform=ax.get_yaxis_transform(),
        ha='right',
        va='bottom',
        fontsize=FONT_TABLE_HEADER,
        fontweight='semibold',
        color=COLOR_TABLE_HEADER,
        clip_on=False,
    )
    ax.text(
        TABLE_X_EXHAUSTIVE,
        TABLE_HEADER_Y,
        r'$D^{\mathrm{exh}}$',
        transform=ax.get_yaxis_transform(),
        ha='right',
        va='bottom',
        fontsize=FONT_TABLE_HEADER,
        fontweight='semibold',
        color=COLOR_TABLE_HEADER,
        clip_on=False,
    )

    for yy, r, winner in zip(y, sub.itertuples(), winner_labels):
        ax.text(
            TABLE_X_RULE,
            yy,
            winner,
            transform=ax.get_yaxis_transform(),
            ha='left',
            va='center',
            fontsize=FONT_TABLE_RULE,
            fontweight='semibold',
            color=COLOR_TABLE_RULE,
            clip_on=False,
        )
        ax.text(
            TABLE_X_SIMPLE,
            yy,
            f'{float(r.best_of_8):.5f}',
            transform=ax.get_yaxis_transform(),
            ha='right',
            va='center',
            fontsize=FONT_TABLE_VALUE,
            color=COLOR_TABLE_VALUE,
            family='monospace',
            clip_on=False,
        )
        ax.text(
            TABLE_X_THEORY,
            yy,
            f'{float(r.theory):.5f}',
            transform=ax.get_yaxis_transform(),
            ha='right',
            va='center',
            fontsize=FONT_TABLE_VALUE,
            color=COLOR_TABLE_VALUE,
            family='monospace',
            clip_on=False,
        )
        ax.text(
            TABLE_X_EXHAUSTIVE,
            yy,
            f'{float(r.exhaustive_min):.5f}',
            transform=ax.get_yaxis_transform(),
            ha='right',
            va='center',
            fontsize=FONT_TABLE_VALUE,
            color=COLOR_TABLE_VALUE,
            family='monospace',
            clip_on=False,
        )

    # ==============================================================
    # AXES
    # ==============================================================
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FONT_Y_TICK, color=COLOR_TEXT)
    ax.invert_yaxis()

    ax.set_xlabel(
        'Mean normalized Hamming distance',
        fontsize=FONT_AXIS_LABEL,
        labelpad=AXIS_LABEL_PAD,
        color=COLOR_TEXT,
    )
    ax.set_ylabel(
        r'Class $(k,a,i)$',
        fontsize=FONT_AXIS_LABEL,
        labelpad=AXIS_LABEL_PAD,
        color=COLOR_TEXT,
    )

    ax.grid(
        axis='x',
        color=COLOR_GRID,
        linewidth=GRID_LINE_WIDTH,
        zorder=0,
    )
    ax.grid(axis='y', visible=False)

    benchmark_min = np.nanmin(np.concatenate([theory, exhaustive, simple]))
    benchmark_max = np.nanmax(np.concatenate([theory, exhaustive, simple]))

    xmin = (
        min(benchmark_min, distribution_min)
        if np.isfinite(distribution_min)
        else benchmark_min
    )
    xmax = (
        max(benchmark_max, distribution_max)
        if np.isfinite(distribution_max)
        else benchmark_max
    )

    span = xmax - xmin
    if span == 0:
        span = max(abs(xmax), 1.0)

    ax.set_xlim(
        xmin - X_PADDING_LEFT * span,
        xmax + X_PADDING_RIGHT * span,
    )

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLOR_SPINE_LEFT)
    ax.spines['bottom'].set_color(COLOR_SPINE_BOTTOM)

    ax.tick_params(
        axis='x',
        labelsize=FONT_X_TICK,
        colors=COLOR_TEXT,
    )
    ax.tick_params(
        axis='y',
        length=0,
        pad=Y_TICK_PAD,
        colors=COLOR_TEXT,
    )

    # ==============================================================
    # TITLE + LEGEND
    # ==============================================================
    ax.set_title(
        'Translation benchmarks within the exhaustive function space',
        loc='left',
        fontsize=FONT_TITLE,
        fontweight='bold',
        color=COLOR_TEXT,
        pad=TITLE_PAD,
    )
    ax.text(
        0,
        1.012,
        'Cyan violins show the exhaustive distribution of admissible canonical translations',
        transform=ax.transAxes,
        ha='left',
        va='bottom',
        fontsize=FONT_SUBTITLE,
        color=COLOR_TEXT_SECONDARY,
    )

    legend_handles = [
        Patch(
            facecolor=COLOR_VIOLIN_FILL,
            edgecolor=COLOR_VIOLIN_EDGE,
            alpha=VIOLIN_ALPHA,
            label='exhaustive distribution',
        ),
        Line2D(
            [0], [0],
            marker='|',
            linestyle='None',
            color=COLOR_THEORY,
            markersize=LEGEND_THEORY_SIZE,
            markeredgewidth=LEGEND_THEORY_WIDTH,
            label=r'$D^{\mathrm{th}}$',
        ),
        Line2D(
            [0], [0],
            marker='o',
            linestyle='None',
            markerfacecolor=COLOR_EXHAUSTIVE_FACE,
            markeredgecolor=COLOR_EXHAUSTIVE_EDGE,
            markersize=LEGEND_EXHAUSTIVE_SIZE,
            label=r'$D^{\mathrm{exh}}$',
        ),
        Line2D(
            [0], [0],
            marker='D',
            linestyle='None',
            markerfacecolor=COLOR_SIMPLE_FACE,
            markeredgecolor=COLOR_SIMPLE_EDGE,
            markersize=LEGEND_SIMPLE_SIZE,
            label=r'$D^{\mathrm{simple}}$',
        ),
    ]

    ax.legend(
        handles=legend_handles,
        frameon=False,
        ncol=LEGEND_NCOL,
        loc='upper right',
        bbox_to_anchor=(LEGEND_X, LEGEND_Y),
        fontsize=FONT_LEGEND,
        labelcolor=COLOR_TEXT,
        handletextpad=LEGEND_HANDLE_TEXT_PAD,
        columnspacing=LEGEND_COLUMN_SPACING,
        borderaxespad=0,
    )

    fig.subplots_adjust(
        left=SUBPLOT_LEFT,
        right=SUBPLOT_RIGHT,
        top=SUBPLOT_TOP,
        bottom=SUBPLOT_BOTTOM,
    )

    # ==============================================================
    # SAVE
    # ==============================================================
    fdir.mkdir(parents=True, exist_ok=True)
    pdf_path = fdir / f'{OUTPUT_BASENAME}.pdf'
    png_path = fdir / f'{OUTPUT_BASENAME}.png'

    fig.savefig(
        pdf_path,
        bbox_inches='tight',
        facecolor=COLOR_BACKGROUND,
    )
    fig.savefig(
        png_path,
        dpi=PNG_DPI,
        bbox_inches='tight',
        facecolor=COLOR_BACKGROUND,
    )
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path('results'))
    args = ap.parse_args()
    tdir = args.results/'tables'
    fdir = args.results/'figures'
    fdir.mkdir(parents=True, exist_ok=True)
    setup_style()
    make_rule_definition_table(tdir)
    cs = add_rule_ids(pd.read_csv(tdir/'class_translation_summary.csv'))
    comp = pd.read_csv(tdir/'sensitivity_best_rule_comparison.csv')
    rw = pd.read_csv(tdir/'sensitivity_occurrence_weighting.csv')
    class_winner_map(cs, comp, fdir)
    occurrence_weighting_plot(rw, fdir, tdir)
    composition_summary(cs, comp, tdir)
    rule_distance_heatmap(cs, fdir)
    exhaustive_plot_updated(cs, Path('data/all_distances.zip'), fdir)

    # Compact scalar summary for manuscript generation.
    c6 = comp[comp.k <= 6]
    mixed = cs[(cs.a > 0) & (cs.i > 0)]
    t3 = 'A|C&I|'
    summary = pd.DataFrame([{
        'classes_total': len(cs), 'classes_k_le_6': int((cs.k <= 6).sum()),
        'mixed_classes_total': len(mixed),
        'T3_among_best_mixed': int(mixed.best_rules.str.split(';').apply(lambda z: t3 in z).sum()),
        'T3_unique_best_mixed': int((mixed.best_rules == t3).sum()),
        'same_best_set_all': int(comp.same_best_rule_set.sum()), 'overlap_best_all': int(comp.overlapping_best_rule.sum()),
        'same_best_set_k_le_6': int(c6.same_best_rule_set.sum()), 'overlap_best_k_le_6': int(c6.overlapping_best_rule.sum()),
    }])
    summary.to_csv(tdir/'enhanced_translation_summary.csv', index=False)


if __name__ == '__main__':
    main()
