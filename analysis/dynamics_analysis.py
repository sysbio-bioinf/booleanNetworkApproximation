from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit, prange

from common import RULE_NAMES, hamming_distance, original_sign_groups, parse_jsonish


@njit(parallel=True, cache=True)
def build_successor(nstates, target_idx, nregs, reg_idx, truth):
    succ = np.empty(nstates, dtype=np.uint32)
    E = len(target_idx)
    for ss in prange(nstates):
        s = np.uint32(ss)
        ns = s
        for e in range(E):
            idx = 0
            nr = nregs[e]
            for j in range(nr):
                idx = (idx << 1) | ((s >> reg_idx[e, j]) & 1)
            out = truth[e, idx]
            mask = np.uint32(1) << np.uint32(target_idx[e])
            if out:
                ns = ns | mask
            else:
                ns = ns & (~mask)
        succ[ss] = ns
    return succ


@njit(cache=True)
def classify_functional_graph(succ):
    N = len(succ)
    attr = np.full(N, -1, dtype=np.int32)
    seen = np.zeros(N, dtype=np.int32)
    is_cycle = np.zeros(N, dtype=np.uint8)
    run = 0
    n_attr = 0

    for start in range(N):
        if attr[start] >= 0:
            continue
        run += 1
        u = start
        while attr[u] < 0 and seen[u] != run:
            seen[u] = run
            u = int(succ[u])

        if attr[u] >= 0:
            aid = attr[u]
        else:
            aid = n_attr
            n_attr += 1
            v = u
            while True:
                attr[v] = aid
                is_cycle[v] = 1
                v = int(succ[v])
                if v == u:
                    break

        v = start
        while attr[v] < 0:
            attr[v] = aid
            v = int(succ[v])

    return attr, is_cycle, n_attr


@njit(cache=True)
def sampled_successor_sensitivity(succ, states, bits, n_variables):
    total = 0.0
    for j in range(len(states)):
        s = int(states[j])
        p = s ^ (1 << int(bits[j]))
        x = np.uint64(succ[s]) ^ np.uint64(succ[p])
        count = 0
        while x != 0:
            x = x & (x - np.uint64(1))
            count += 1
        total += count / n_variables
    return total / len(states)


def local_translation_truth(regulators, activators, inhibitors, rule_index):
    k = len(regulators)
    if k < 2:
        raise ValueError("Translation truth only called for k>=2")
    act_and = rule_index >= 4
    inhibitor_and = rule_index % 2 == 1
    combine_and = rule_index in (2, 3, 6, 7)
    out = np.zeros(1 << k, dtype=np.uint8)
    for row in range(1 << k):
        vals = {}
        for j, name in enumerate(regulators):
            vals[name] = (row >> (k - 1 - j)) & 1
        Avals = [vals[x] for x in activators]
        Ivals = [vals[x] for x in inhibitors]

        if not Avals:
            # The activator clause and center operator are absent.
            Iraw = int(all(Ivals)) if inhibitor_and else int(any(Ivals))
            out[row] = 1 - Iraw
        elif not Ivals:
            # The inhibitor clause and center operator are absent.
            out[row] = int(all(Avals)) if act_and else int(any(Avals))
        else:
            Aagg = int(all(Avals)) if act_and else int(any(Avals))
            Iraw = int(all(Ivals)) if inhibitor_and else int(any(Ivals))
            Iagg = 1 - Iraw
            out[row] = (Aagg & Iagg) if combine_and else (Aagg | Iagg)
    return out


def prepare_model(g):
    targets = list(g["target"].astype(str))
    regulators_per_eq = [list(parse_jsonish(x, default=[]))
                         for x in g["regulators"]]
    variables = sorted(set(targets).union(
        *[set(r) for r in regulators_per_eq]))
    vindex = {v: j for j, v in enumerate(variables)}
    max_k = max((len(r) for r in regulators_per_eq), default=0)
    max_entries = 1 << max_k
    E = len(g)

    target_idx = np.zeros(E, dtype=np.int32)
    nregs = np.zeros(E, dtype=np.int32)
    reg_idx = np.zeros((E, max(1, max_k)), dtype=np.int32)
    original_truth = np.zeros((E, max_entries), dtype=np.uint8)
    variant_truth = [np.zeros((E, max_entries), dtype=np.uint8)
                     for _ in range(8)]
    equation_distances = np.full((E, 8), np.nan, dtype=float)
    translated = np.zeros(E, dtype=np.uint8)

    for e, (_, row) in enumerate(g.iterrows()):
        regs = regulators_per_eq[e]
        k = len(regs)
        target_idx[e] = vindex[str(row["target"])]
        nregs[e] = k
        for j, name in enumerate(regs):
            reg_idx[e, j] = vindex[name]

        tt = parse_jsonish(row["truth_table"], default=[])
        orig = np.asarray([int(out) for _, out in tt], dtype=np.uint8)
        original_truth[e, :len(orig)] = orig

        if k >= 2:
            activators, inhibitors = original_sign_groups(row["mapping"])
            if len(activators) + len(inhibitors) != k:
                raise RuntimeError(
                    f"Sign mapping mismatch {row['model_name']}:{row['target']}")
            translated[e] = 1
            for r in range(8):
                tr = local_translation_truth(regs, activators, inhibitors, r)
                variant_truth[r][e, :len(tr)] = tr
                equation_distances[e, r] = hamming_distance(orig, tr)
        else:
            for r in range(8):
                variant_truth[r][e, :len(orig)] = orig
                equation_distances[e, r] = 0.0

    return {
        "variables": variables,
        "target_idx": target_idx,
        "nregs": nregs,
        "reg_idx": reg_idx,
        "original_truth": original_truth,
        "variant_truth": variant_truth,
        "equation_distances": equation_distances,
        "translated_mask": translated.astype(bool),
    }


def canonical_cycles(succ, attr, is_cycle, n_attr):
    cycle_nodes = np.flatnonzero(is_cycle)
    first = np.full(n_attr, -1, dtype=np.int64)
    for node in cycle_nodes:
        aid = int(attr[node])
        if first[aid] < 0:
            first[aid] = int(node)
    cycles = []
    for aid in range(n_attr):
        start = int(first[aid])
        seq = [start]
        u = int(succ[start])
        while u != start:
            seq.append(u)
            u = int(succ[u])
        m = min(seq)
        pos = seq.index(m)
        seq = seq[pos:] + seq[:pos]
        cycles.append(tuple(seq))
    return cycles


def summarize_dynamics(succ):
    attr, cyc, n_attr = classify_functional_graph(succ)
    cycles = canonical_cycles(succ, attr, cyc, n_attr)
    basins = np.bincount(attr, minlength=n_attr).astype(np.int64)
    lengths = np.asarray([len(c) for c in cycles], dtype=np.int64)
    return {
        "attr": attr,
        "cycles": cycles,
        "basins": basins,
        "n_attractors": int(n_attr),
        "n_fixed": int(np.sum(lengths == 1)),
        "n_cyclic": int(np.sum(lengths > 1)),
        "mean_cycle_length": float(lengths.mean()) if len(lengths) else np.nan,
        "max_cycle_length": int(lengths.max()) if len(lengths) else 0,
    }


def cycle_distance(A, B, n_variables):
    if A == B:
        return 0.0

    def directed(X, Y):
        vals = []
        for x in X:
            vals.append(min(((int(x) ^ int(y)).bit_count() / n_variables)
                        for y in Y))
        return sum(vals) / len(vals)
    return 0.5 * (directed(A, B) + directed(B, A))


def compare_dynamics(orig_succ, orig, var_succ, var, n_variables):
    N = len(orig_succ)
    successor_agreement = float(np.mean(orig_succ == var_succ))

    orig_map = {c: j for j, c in enumerate(orig["cycles"])}
    var_map = {c: j for j, c in enumerate(var["cycles"])}
    common = set(orig_map).intersection(var_map)

    var_to_orig = np.full(var["n_attractors"], -1, dtype=np.int32)
    for c in common:
        var_to_orig[var_map[c]] = orig_map[c]
    mapped = var_to_orig[var["attr"]]
    same_attractor_fraction = float(np.mean(mapped == orig["attr"]))

    # Total variation between basin distributions indexed by exact attractor identity.
    all_keys = set(orig_map).union(var_map)
    tv = 0.0
    for c in all_keys:
        po = orig["basins"][orig_map[c]] / N if c in orig_map else 0.0
        pv = var["basins"][var_map[c]] / N if c in var_map else 0.0
        tv += abs(po - pv)
    tv *= 0.5

    # Nearest translated attractor in state space for every original attractor.
    nearest = []
    for c in orig["cycles"]:
        nearest.append(min(cycle_distance(c, d, n_variables)
                       for d in var["cycles"]))
    nearest = np.asarray(nearest, dtype=float)
    basin_weights = orig["basins"] / N

    return {
        "successor_agreement": successor_agreement,
        "exact_common_attractors": len(common),
        "fraction_original_attractors_preserved": len(common) / orig["n_attractors"] if orig["n_attractors"] else np.nan,
        "fraction_translated_attractors_matching_original": len(common) / var["n_attractors"] if var["n_attractors"] else np.nan,
        "same_attractor_state_fraction": same_attractor_fraction,
        "basin_total_variation": float(tv),
        "mean_nearest_attractor_distance": float(nearest.mean()) if len(nearest) else np.nan,
        "basin_weighted_nearest_attractor_distance": float(np.sum(nearest * basin_weights)) if len(nearest) else np.nan,
    }


def run_dynamics(df, out_dir, max_variables=23, robustness_samples=10000, seed=20260917):
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Determine eligible models exactly as in the dataset flags plus state-space threshold.
    models = []
    for name, g in df.groupby("model_name", sort=True):
        targets = set(g["target"].astype(str))
        regs = set()
        for x in g["regulators"]:
            regs.update(parse_jsonish(x, default=[]))
        nvars = len(targets | regs)
        if nvars <= max_variables and bool(g["is_usable_dynamical_analysis"].all()):
            models.append((name, g.copy(), nvars))

    rng = np.random.default_rng(seed)
    result_rows = []
    attractor_rows = []

    for mi, (name, g, nvars) in enumerate(models, start=1):
        prep = prepare_model(g)
        Nstates = 1 << nvars
        print(
            f"[{mi}/{len(models)}] {name}: {nvars} variables, {Nstates:,} states", flush=True)

        orig_succ = build_successor(
            Nstates, prep["target_idx"], prep["nregs"], prep["reg_idx"], prep["original_truth"])
        orig = summarize_dynamics(orig_succ)

        nsamp = min(robustness_samples, Nstates * max(1, nvars))
        sample_states = rng.integers(0, Nstates, size=nsamp, dtype=np.uint32)
        sample_bits = rng.integers(0, nvars, size=nsamp, dtype=np.int32)
        orig_rob = sampled_successor_sensitivity(
            orig_succ, sample_states, sample_bits, nvars)

        for aid, (cycle, basin) in enumerate(zip(orig["cycles"], orig["basins"])):
            attractor_rows.append({
                "model_name": name, "variant": "original", "attractor_id": aid,
                "cycle_length": len(cycle), "basin_size": int(basin),
                "basin_fraction": float(basin / Nstates),
                "cycle_states": ";".join(map(str, cycle)),
            })

        translated_mask = prep["translated_mask"]
        n_translated = int(translated_mask.sum())

        for r, rname in enumerate(RULE_NAMES):
            var_succ = build_successor(
                Nstates, prep["target_idx"], prep["nregs"], prep["reg_idx"], prep["variant_truth"][r])
            var = summarize_dynamics(var_succ)
            cmp = compare_dynamics(orig_succ, orig, var_succ, var, nvars)
            var_rob = sampled_successor_sensitivity(
                var_succ, sample_states, sample_bits, nvars)

            eqd = prep["equation_distances"][:, r]
            changed_mask = translated_mask & (eqd > 0)
            result_rows.append({
                "model_name": name,
                "author": g["author"].iloc[0],
                "year": int(g["year"].iloc[0]),
                "rule": rname,
                "n_variables": nvars,
                "n_equations": len(g),
                "n_translated_equations": n_translated,
                "n_truth_tables_changed": int(changed_mask.sum()),
                "fraction_equations_changed": float(changed_mask.sum() / len(g)),
                "mean_equation_hamming_all": float(eqd.mean()),
                "mean_equation_hamming_translated": float(eqd[translated_mask].mean()) if n_translated else 0.0,
                "max_equation_hamming": float(eqd.max()),
                "original_attractors": orig["n_attractors"],
                "translated_attractors": var["n_attractors"],
                "delta_attractor_count": var["n_attractors"] - orig["n_attractors"],
                "original_fixed_points": orig["n_fixed"],
                "translated_fixed_points": var["n_fixed"],
                "original_cyclic_attractors": orig["n_cyclic"],
                "translated_cyclic_attractors": var["n_cyclic"],
                "original_mean_cycle_length": orig["mean_cycle_length"],
                "translated_mean_cycle_length": var["mean_cycle_length"],
                "original_max_cycle_length": orig["max_cycle_length"],
                "translated_max_cycle_length": var["max_cycle_length"],
                "original_transition_sensitivity": orig_rob,
                "translated_transition_sensitivity": var_rob,
                "delta_transition_sensitivity": var_rob - orig_rob,
                **cmp,
            })

            for aid, (cycle, basin) in enumerate(zip(var["cycles"], var["basins"])):
                attractor_rows.append({
                    "model_name": name, "variant": rname, "attractor_id": aid,
                    "cycle_length": len(cycle), "basin_size": int(basin),
                    "basin_fraction": float(basin / Nstates),
                    "cycle_states": ";".join(map(str, cycle)),
                })

            del var_succ, var

        del orig_succ, orig

    results = pd.DataFrame(result_rows)
    attractors = pd.DataFrame(attractor_rows)
    results.to_csv(tables_dir / "dynamics_model_rule_results.csv", index=False)
    attractors.to_csv(tables_dir / "dynamics_attractors.csv", index=False)

    # Aggregate by rule and overall.
    agg_rows = []
    for rname, g in results.groupby("rule", sort=False):
        agg_rows.append({
            "rule": rname,
            "models": len(g),
            "mean_equation_hamming": g["mean_equation_hamming_all"].mean(),
            "median_equation_hamming": g["mean_equation_hamming_all"].median(),
            "mean_successor_agreement": g["successor_agreement"].mean(),
            "median_successor_agreement": g["successor_agreement"].median(),
            "mean_fraction_attractors_preserved": g["fraction_original_attractors_preserved"].mean(),
            "median_fraction_attractors_preserved": g["fraction_original_attractors_preserved"].median(),
            "mean_same_attractor_state_fraction": g["same_attractor_state_fraction"].mean(),
            "median_same_attractor_state_fraction": g["same_attractor_state_fraction"].median(),
            "mean_basin_total_variation": g["basin_total_variation"].mean(),
            "median_basin_total_variation": g["basin_total_variation"].median(),
            "mean_abs_delta_attractor_count": np.abs(g["delta_attractor_count"]).mean(),
            "mean_abs_delta_transition_sensitivity": np.abs(g["delta_transition_sensitivity"]).mean(),
        })
    pd.DataFrame(agg_rows).to_csv(
        tables_dir / "dynamics_rule_summary.csv", index=False)

    # Correlations between equation-level distortion and dynamical preservation.
    from scipy.stats import spearmanr
    corr_rows = []
    targets = [
        "successor_agreement",
        "fraction_original_attractors_preserved",
        "same_attractor_state_fraction",
        "basin_total_variation",
        "basin_weighted_nearest_attractor_distance",
        "delta_attractor_count",
        "delta_transition_sensitivity",
    ]
    for col in targets:
        y = results[col].to_numpy(float)
        if col in ("delta_attractor_count", "delta_transition_sensitivity"):
            y = np.abs(y)
        stat = spearmanr(
            results["mean_equation_hamming_all"], y, nan_policy="omit")
        corr_rows.append({"outcome": col, "spearman_rho": float(
            stat.statistic), "p_value": float(stat.pvalue), "N": len(results)})
    pd.DataFrame(corr_rows).to_csv(
        tables_dir / "dynamics_hamming_correlations.csv", index=False)

    # Figures.
    plt.rcParams.update({"font.size": 9})
    rule_order = RULE_NAMES

    # Attractor preservation by rule.
    data = [results.loc[results.rule == r, "fraction_original_attractors_preserved"].to_numpy(
        float) for r in rule_order]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.boxplot(data, tick_labels=rule_order, showfliers=False)
    ax.set_ylabel("Fraction of original attractors preserved")
    ax.set_xlabel("Permutation-invariant translation")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "dynamics_attractor_preservation_by_rule.pdf", bbox_inches="tight")
    plt.close(fig)

    # State-transition agreement by rule.
    data = [results.loc[results.rule == r, "successor_agreement"].to_numpy(
        float) for r in rule_order]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.boxplot(data, tick_labels=rule_order, showfliers=False)
    ax.set_ylabel("Fraction of states with identical successor")
    ax.set_xlabel("Permutation-invariant translation")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "dynamics_successor_agreement_by_rule.pdf", bbox_inches="tight")
    plt.close(fig)

    # Equation Hamming vs successor agreement.
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(results["mean_equation_hamming_all"],
               results["successor_agreement"], s=14)
    ax.set_xlabel("Mean equation-level normalized Hamming distance")
    ax.set_ylabel("State-transition agreement")
    fig.tight_layout()
    fig.savefig(figures_dir / "dynamics_hamming_vs_successor.pdf",
                bbox_inches="tight")
    plt.close(fig)

    # Equation Hamming vs attractor preservation.
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(results["mean_equation_hamming_all"],
               results["fraction_original_attractors_preserved"], s=14)
    ax.set_xlabel("Mean equation-level normalized Hamming distance")
    ax.set_ylabel("Fraction of original attractors preserved")
    fig.tight_layout()
    fig.savefig(figures_dir / "dynamics_hamming_vs_attractors.pdf",
                bbox_inches="tight")
    plt.close(fig)

    # Effect of model size.
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.scatter(results["n_variables"],
               results["fraction_original_attractors_preserved"], s=14)
    ax.set_xlabel("Model variables")
    ax.set_ylabel("Fraction of original attractors preserved")
    fig.tight_layout()
    fig.savefig(figures_dir / "dynamics_model_size_vs_attractors.pdf",
                bbox_inches="tight")
    plt.close(fig)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=Path("data/biological_equations.tsv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--max-variables", type=int, default=23)
    ap.add_argument("--robustness-samples", type=int, default=10000)
    args = ap.parse_args()
    df = pd.read_csv(args.data, sep="\t")
    results = run_dynamics(df, args.out, max_variables=args.max_variables,
                           robustness_samples=args.robustness_samples)
    print(
        f"Analyzed {results['model_name'].nunique()} models x {results['rule'].nunique()} translations = {len(results)} comparisons")


if __name__ == "__main__":
    main()
