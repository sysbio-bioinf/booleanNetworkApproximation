from __future__ import annotations

import argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

from common import RULE_NAMES, mapping_counts, parse_jsonish
from dynamics_analysis import (
    prepare_model, build_successor, summarize_dynamics, compare_dynamics,
    sampled_successor_sensitivity,
)

RULE_ID = {r: f'T{j+1}' for j, r in enumerate(RULE_NAMES)}


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n-rank)*p[idx])
        val = max(val, prev)
        prev = val
        adj[idx] = val
    return adj


def build_class_maps(tdir: Path):
    cs = pd.read_csv(tdir/'class_translation_summary.csv')
    sc = pd.read_csv(tdir/'sensitivity_best_rule_comparison.csv')
    rw = pd.read_csv(tdir/'sensitivity_occurrence_weighting.csv')
    # Global occurrence-weighted scores are used only as a final deterministic
    # tie-breaker; they never displace a rule that is not tied at the class level.
    global_occ = {}
    for rr, gg in rw.groupby('rule'):
        global_occ[rr] = float(np.average(
            gg.occurrence_weighted_distance, weights=gg.occurrences))
    dedup = {}
    for _, r in cs.iterrows():
        winners = [x for x in str(r.best_rules).split(';') if x in RULE_NAMES]
        if len(winners) > 1:
            sub = rw[(rw.k == r.k) & (rw.a == r.a) & (
                rw.i == r.i) & (rw.rule.isin(winners))]
            if len(sub):
                m = float(sub.occurrence_weighted_distance.min())
                winners = sub.loc[np.isclose(
                    sub.occurrence_weighted_distance, m), 'rule'].tolist()
        if len(winners) > 1:
            mg = min(global_occ[x] for x in winners)
            winners = [x for x in winners if np.isclose(global_occ[x], mg)]
        dedup[(int(r.k), int(r.a), int(r.i))] = RULE_NAMES.index(
            sorted(winners, key=lambda x: RULE_NAMES.index(x))[0]) if winners else 2
    occ = {}
    for _, r in sc.iterrows():
        winners = [x for x in str(r.occurrence_best).split(
            ';') if x in RULE_NAMES]
        if len(winners) > 1:
            mg = min(global_occ[x] for x in winners)
            winners = [x for x in winners if np.isclose(global_occ[x], mg)]
        occ[(int(r.k), int(r.a), int(r.i))] = RULE_NAMES.index(
            sorted(winners, key=lambda x: RULE_NAMES.index(x))[0]) if winners else 2
    return dedup, occ


def model_class_truth(prep, g, class_map):
    E = len(g)
    truth = np.zeros_like(prep['original_truth'])
    eqdist = np.zeros(E, float)
    selected = []
    for e, (_, row) in enumerate(g.iterrows()):
        k = int(row['n_regulators'])
        if k < 2:
            n = 1 << k
            truth[e, :n] = prep['original_truth'][e, :n]
            eqdist[e] = 0.0
            selected.append('unchanged')
            continue
        a, i = mapping_counts(row['mapping'])
        ridx = class_map.get((k, a, i), None)
        if ridx is None:
            n = 1 << k
            truth[e, :n] = prep['original_truth'][e, :n]
            eqdist[e] = 0.0
            selected.append('unchanged')
            continue
        n = 1 << k
        truth[e, :n] = prep['variant_truth'][ridx][e, :n]
        eqdist[e] = prep['equation_distances'][e, ridx]
        selected.append(RULE_ID[RULE_NAMES[ridx]])
    return truth, eqdist, selected


def cycle_edit_distance(A, B, nvars, gap=1.0):
    p, q = len(A), len(B)
    dp = np.zeros((p+1, q+1), float)
    dp[:, 0] = np.arange(p+1)*gap
    dp[0, :] = np.arange(q+1)*gap
    for i in range(1, p+1):
        ai = int(A[i-1])
        for j in range(1, q+1):
            sub = (ai ^ int(B[j-1])).bit_count()/nvars
            dp[i, j] = min(dp[i-1, j-1]+sub, dp[i-1, j]+gap, dp[i, j-1]+gap)
    return float(dp[p, q])


def rotate(seq, o):
    if len(seq) <= 1:
        return seq
    o %= len(seq)
    return seq[o:]+seq[:o]


@lru_cache(maxsize=200000)
def cyclic_similarity_cached(A, B, nvars):
    A = list(A)
    B = list(B)
    if tuple(A) == tuple(B):
        return 1.0
    if len(A) == 1 and len(B) == 1:
        return 1.0-((int(A[0]) ^ int(B[0])).bit_count()/nvars)
    best = float('inf')
    for oa in range(len(A)):
        ra = rotate(A, oa)
        for ob in range(len(B)):
            rb = rotate(B, ob)
            d = cycle_edit_distance(ra, rb, nvars, 1.0)
            if d < best:
                best = d
    return max(0.0, min(1.0, 1.0-best/max(len(A), len(B))))


def dp_set_similarity(orig_cycles, orig_basins, var_cycles, var_basins, nvars):
    """Bidirectional best-match similarity using cyclic DP.

    Fixed-point blocks are evaluated vectorially; DP is only needed when at
    least one member of a pair is a genuine cycle. This gives exactly the same
    state-Hamming similarity for fixed points and the same cyclic DP score for
    cycles as the scalar definition above.
    """
    if not orig_cycles or not var_cycles:
        return dict(dp_preservation=np.nan, dp_non_novelty=np.nan, dp_overall=np.nan,
                    dp_basin_weighted_preservation=np.nan, dp_basin_weighted_non_novelty=np.nan,
                    dp_basin_weighted_overall=np.nan)
    no, nv = len(orig_cycles), len(var_cycles)
    best_o = np.zeros(no, float)
    best_v = np.zeros(nv, float)
    ofix = [j for j, c in enumerate(orig_cycles) if len(c) == 1]
    vfix = [j for j, c in enumerate(var_cycles) if len(c) == 1]
    ocyc = [j for j, c in enumerate(orig_cycles) if len(c) > 1]
    vcyc = [j for j, c in enumerate(var_cycles) if len(c) > 1]

    # Fast exact pairwise similarities for fixed points.
    if ofix and vfix:
        oa = np.asarray([orig_cycles[j][0]
                        for j in ofix], dtype=np.uint64)[:, None]
        va = np.asarray([var_cycles[j][0]
                        for j in vfix], dtype=np.uint64)[None, :]
        sim = 1.0-np.bitwise_count(np.bitwise_xor(oa, va)).astype(float)/nvars
        mo = sim.max(axis=1)
        mv = sim.max(axis=0)
        for pos, j in enumerate(ofix):
            best_o[j] = mo[pos]
        for pos, j in enumerate(vfix):
            best_v[j] = mv[pos]

    # Pairs in which at least one attractor is cyclic use the DP definition.
    pairs = []
    for i in ocyc:
        for j in range(nv):
            pairs.append((i, j))
    for i in ofix:
        for j in vcyc:
            pairs.append((i, j))
    for i, j in pairs:
        A = tuple(int(x) for x in orig_cycles[i])
        B = tuple(int(x) for x in var_cycles[j])
        s = cyclic_similarity_cached(A, B, int(nvars))
        if s > best_o[i]:
            best_o[i] = s
        if s > best_v[j]:
            best_v[j] = s

    P = float(best_o.mean())
    N = float(best_v.mean())
    H = 0.0 if P+N == 0 else 2*P*N/(P+N)
    ow = np.asarray(orig_basins, float)
    ow /= ow.sum()
    vw = np.asarray(var_basins, float)
    vw /= vw.sum()
    Pw = float(np.sum(ow*best_o))
    Nw = float(np.sum(vw*best_v))
    Hw = 0.0 if Pw+Nw == 0 else 2*Pw*Nw/(Pw+Nw)
    return dict(dp_preservation=P, dp_non_novelty=N, dp_overall=H,
                dp_basin_weighted_preservation=Pw, dp_basin_weighted_non_novelty=Nw,
                dp_basin_weighted_overall=Hw)


def parse_cycles_table(adf, model, variant):
    g = adf[(adf.model_name == model) & (
        adf.variant == variant)].sort_values('attractor_id')
    cycles = []
    basins = []
    for _, r in g.iterrows():
        cycles.append(tuple(int(x)
                      for x in str(r.cycle_states).split(';') if str(x) != ''))
        basins.append(int(r.basin_size))
    return cycles, np.asarray(basins, dtype=np.int64)


def add_class_variants(df, results, attractors, tdir, max_variables=23, robustness_samples=10000, seed=20260917):
    dedup_map, occ_map = build_class_maps(tdir)
    maps = [('T_class', dedup_map), ('T_occ', occ_map)]
    models = []
    for name, g in df.groupby('model_name', sort=True):
        targets = set(g.target.astype(str))
        regs = set()
        for x in g.regulators:
            regs.update(parse_jsonish(x, default=[]))
        nvars = len(targets | regs)
        if nvars <= max_variables and bool(g.is_usable_dynamical_analysis.all()):
            models.append((name, g.copy(), nvars))
    rng = np.random.default_rng(seed)
    rows = []
    arows = []
    selrows = []
    for mi, (name, g, nvars) in enumerate(models, 1):
        print(f'[class variants {mi}/{len(models)}] {name}', flush=True)
        prep = prepare_model(g)
        Nstates = 1 << nvars
        orig_succ = build_successor(
            Nstates, prep['target_idx'], prep['nregs'], prep['reg_idx'], prep['original_truth'])
        orig = summarize_dynamics(orig_succ)
        nsamp = min(robustness_samples, Nstates*max(1, nvars))
        states = rng.integers(0, Nstates, size=nsamp, dtype=np.uint32)
        bits = rng.integers(0, nvars, size=nsamp, dtype=np.int32)
        orig_sens = sampled_successor_sensitivity(
            orig_succ, states, bits, nvars)
        for vname, cmap in maps:
            truth, eqd, selected = model_class_truth(prep, g, cmap)
            vsucc = build_successor(
                Nstates, prep['target_idx'], prep['nregs'], prep['reg_idx'], truth)
            var = summarize_dynamics(vsucc)
            cmp = compare_dynamics(orig_succ, orig, vsucc, var, nvars)
            vsens = sampled_successor_sensitivity(vsucc, states, bits, nvars)
            translated = prep['translated_mask']
            changed = translated & (eqd > 0)
            rows.append({
                'model_name': name, 'author': g.author.iloc[0], 'year': int(g.year.iloc[0]), 'rule': vname,
                'n_variables': nvars, 'n_equations': len(g), 'n_translated_equations': int(translated.sum()),
                'n_truth_tables_changed': int(changed.sum()), 'fraction_equations_changed': float(changed.sum()/len(g)),
                'mean_equation_hamming_all': float(eqd.mean()),
                'mean_equation_hamming_translated': float(eqd[translated].mean()) if translated.any() else 0.0,
                'max_equation_hamming': float(eqd.max()),
                'original_attractors': orig['n_attractors'], 'translated_attractors': var['n_attractors'],
                'delta_attractor_count': var['n_attractors']-orig['n_attractors'],
                'original_fixed_points': orig['n_fixed'], 'translated_fixed_points': var['n_fixed'],
                'original_cyclic_attractors': orig['n_cyclic'], 'translated_cyclic_attractors': var['n_cyclic'],
                'original_mean_cycle_length': orig['mean_cycle_length'], 'translated_mean_cycle_length': var['mean_cycle_length'],
                'original_max_cycle_length': orig['max_cycle_length'], 'translated_max_cycle_length': var['max_cycle_length'],
                'original_transition_sensitivity': orig_sens, 'translated_transition_sensitivity': vsens,
                'delta_transition_sensitivity': vsens-orig_sens, **cmp,
            })
            for aid, (cycle, basin) in enumerate(zip(var['cycles'], var['basins'])):
                arows.append({'model_name': name, 'variant': vname, 'attractor_id': aid, 'cycle_length': len(cycle),
                              'basin_size': int(basin), 'basin_fraction': float(basin/Nstates), 'cycle_states': ';'.join(map(str, cycle))})
            for e, (_, erow) in enumerate(g.iterrows()):
                selrows.append({'model_name': name, 'target': erow.target, 'variant': vname, 'k': int(erow.n_regulators),
                                'selected_rule': selected[e], 'equation_hamming': float(eqd[e])})
            del vsucc, var
        del orig_succ, orig
    aug = pd.concat([results, pd.DataFrame(rows)], ignore_index=True)
    aaug = pd.concat([attractors, pd.DataFrame(arows)], ignore_index=True)
    pd.DataFrame(selrows).to_csv(
        tdir/'dynamics_class_variant_selections.csv', index=False)
    return aug, aaug


def add_dp_metrics(results, attractors):
    rows = []
    for idx, r in results.iterrows():
        model = r.model_name
        variant = r.rule
        nvars = int(r.n_variables)
        oc, ob = parse_cycles_table(attractors, model, 'original')
        vc, vb = parse_cycles_table(attractors, model, variant)
        m = dp_set_similarity(oc, ob, vc, vb, nvars)
        rows.append(m)
        if (idx+1) % 40 == 0:
            print(f'[DP {idx+1}/{len(results)}]', flush=True)
    mdf = pd.DataFrame(rows, index=results.index)
    return pd.concat([results, mdf], axis=1)


def robustness_tests(results, tdir):
    x = results[results.rule.isin(RULE_NAMES)].copy()
    x['original_transition_robustness'] = 1-x.original_transition_sensitivity
    x['translated_transition_robustness'] = 1 - \
        x.translated_transition_sensitivity
    x['delta_transition_robustness'] = x.translated_transition_robustness - \
        x.original_transition_robustness
    rows = []
    for r, g in x.groupby('rule', sort=False):
        vals = g.delta_transition_robustness.to_numpy(float)
        nz = vals[~np.isclose(vals, 0)]
        res = wilcoxon(vals, zero_method='wilcox',
                       alternative='two-sided') if len(nz) else None
        rows.append({'rule': r, 'rule_id': RULE_ID[r], 'models': len(g), 'mean_delta_robustness': float(vals.mean()),
                     'median_delta_robustness': float(np.median(vals)), 'q25_delta_robustness': float(np.quantile(vals, .25)),
                     'q75_delta_robustness': float(np.quantile(vals, .75)), 'models_increased': int((vals > 0).sum()),
                     'models_decreased': int((vals < 0).sum()), 'wilcoxon_p': float(res.pvalue) if res else 1.0})
    out = pd.DataFrame(rows)
    out['holm_p'] = holm_adjust(out.wilcoxon_p)
    out.to_csv(tdir/'dynamics_robustness_tests.csv', index=False)
    return x, out


def aggregate_variants(results, tdir):
    rows = []
    for r, g in results.groupby('rule', sort=False):
        rows.append({'variant': r, 'models': len(g), 'mean_equation_hamming': g.mean_equation_hamming_all.mean(),
                     'median_successor_agreement': g.successor_agreement.median(),
                     'mean_successor_agreement': g.successor_agreement.mean(),
                     'median_exact_attractor_preservation': g.fraction_original_attractors_preserved.median(),
                     'mean_exact_attractor_preservation': g.fraction_original_attractors_preserved.mean(),
                     'median_same_attractor_state_fraction': g.same_attractor_state_fraction.median(),
                     'mean_same_attractor_state_fraction': g.same_attractor_state_fraction.mean(),
                     'median_dp_preservation': g.dp_preservation.median(), 'mean_dp_preservation': g.dp_preservation.mean(),
                     'median_dp_non_novelty': g.dp_non_novelty.median(), 'mean_dp_non_novelty': g.dp_non_novelty.mean(),
                     'median_dp_overall': g.dp_overall.median(), 'mean_dp_overall': g.dp_overall.mean(),
                     'median_dp_basin_weighted_overall': g.dp_basin_weighted_overall.median(),
                     'mean_dp_basin_weighted_overall': g.dp_basin_weighted_overall.mean(),
                     'median_basin_total_variation': g.basin_total_variation.median(),
                     'mean_abs_delta_robustness': np.abs(-g.delta_transition_sensitivity).mean(),
                     'median_delta_robustness': np.median(-g.delta_transition_sensitivity),
                     'models_all_original_attractors_exact': int(np.isclose(g.fraction_original_attractors_preserved, 1).sum())})
    pd.DataFrame(rows).to_csv(
        tdir/'dynamics_variant_summary_enhanced.csv', index=False)

    # Within-model association across fixed rules only, including DP outcome.
    fixed = results[results.rule.isin(RULE_NAMES)]
    rows = []
    outcomes = ['successor_agreement', 'fraction_original_attractors_preserved',
                'same_attractor_state_fraction', 'dp_preservation', 'dp_overall', 'basin_total_variation']
    for model, g in fixed.groupby('model_name'):
        for out in outcomes:
            stat = spearmanr(g.mean_equation_hamming_all, g[out])
            rows.append({'model_name': model, 'outcome': out, 'rho': float(
                stat.statistic) if np.isfinite(stat.statistic) else np.nan})
    pd.DataFrame(rows).to_csv(
        tdir/'dynamics_within_model_correlations_enhanced.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path,
                    default=Path('data/biological_equations.tsv'))
    ap.add_argument('--results', type=Path, default=Path('results'))
    ap.add_argument('--max-variables', type=int, default=23)
    ap.add_argument('--robustness-samples', type=int, default=10000)
    args = ap.parse_args()
    tdir = args.results/'tables'
    df = pd.read_csv(args.data, sep='\t')
    results = pd.read_csv(tdir/'dynamics_model_rule_results.csv')
    attractors = pd.read_csv(tdir/'dynamics_attractors.csv')

    # Add explicit robustness columns to the original fixed-rule results.
    results['original_transition_robustness'] = 1 - \
        results.original_transition_sensitivity
    results['translated_transition_robustness'] = 1 - \
        results.translated_transition_sensitivity
    results['delta_transition_robustness'] = results.translated_transition_robustness - \
        results.original_transition_robustness
    checkpoint = tdir/'dynamics_pre_dp_augmented.csv'
    checkpoint_a = tdir/'dynamics_attractors_all_variants.csv'
    if checkpoint.exists() and checkpoint_a.exists():
        aug = pd.read_csv(checkpoint)
        aaug = pd.read_csv(checkpoint_a)
    else:
        aug, aaug = add_class_variants(
            df, results, attractors, tdir, args.max_variables, args.robustness_samples)
        aug['original_transition_robustness'] = 1 - \
            aug.original_transition_sensitivity
        aug['translated_transition_robustness'] = 1 - \
            aug.translated_transition_sensitivity
        aug['delta_transition_robustness'] = aug.translated_transition_robustness - \
            aug.original_transition_robustness
        aug.to_csv(checkpoint, index=False)
        aaug.to_csv(checkpoint_a, index=False)

    # Ensure columns also exist when the checkpoint was read.
    aug['original_transition_robustness'] = 1 - \
        aug.original_transition_sensitivity
    aug['translated_transition_robustness'] = 1 - \
        aug.translated_transition_sensitivity
    aug['delta_transition_robustness'] = aug.translated_transition_robustness - \
        aug.original_transition_robustness
    aug = add_dp_metrics(aug, aaug)
    aug.to_csv(tdir/'dynamics_all_variants_enhanced.csv', index=False)
    aaug.to_csv(tdir/'dynamics_attractors_all_variants.csv', index=False)
    _, tests = robustness_tests(aug, tdir)
    aggregate_variants(aug, tdir)
    print(tests[['rule_id', 'median_delta_robustness', 'holm_p']
                ].to_string(index=False))


if __name__ == '__main__':
    main()
