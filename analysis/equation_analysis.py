from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (
    RULE_NAMES, boolean_metrics, hamming_distance, mapping_counts,
    parse_jsonish, pattern_truth, theoretical_lower_bound,
    translation_truth, spearman_with_p,
)

METRICS = [
    "output_bias",
    "output_entropy",
    "normalized_nested_canalization_depth",
    "robustness",
    "spectral_entropy",
    "spectral_flatness",
]


def load_canonicalizer(script_path: Path):
    spec = importlib.util.spec_from_file_location("canonicalizer", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def read_exhaustive(zip_path: Path):
    dfs = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            m = re.search(r"k(\d+)_a(\d+)_i(\d+)", name)
            if not m:
                continue
            key = tuple(map(int, m.groups()))
            dfs[key] = pd.read_csv(io.BytesIO(z.read(name)), sep="\t")
    return dfs


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(values)),
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def make_screening_tables(df, tables_dir):
    const = df["is_constant"].astype(str).eq("True")
    single = df["n_regulators"].eq(1)
    degenerate = df["is_degenerate"].astype(bool)
    non_unate = ~df["is_unate"].astype(bool)
    too_many = df["n_regulators"].gt(10)
    usable = df["is_usable_pattern_search"].astype(bool)

    reason = np.full(len(df), "retained", dtype=object)
    reason[const.to_numpy()] = "constant"
    reason[(reason == "retained") & single.to_numpy()] = "single regulator"
    reason[(reason == "retained") & degenerate.to_numpy()] = "degenerate"
    reason[(reason == "retained") & non_unate.to_numpy()] = "non-unate"
    reason[(reason == "retained") & too_many.to_numpy()] = ">10 regulators"
    assert np.all((reason == "retained") == usable.to_numpy())

    order = ["retained", "constant", "single regulator",
             "degenerate", "non-unate", ">10 regulators"]
    screening = pd.DataFrame({
        "category": order,
        "count": [int(np.sum(reason == r)) for r in order],
    })
    screening["percent"] = 100 * screening["count"] / len(df)
    screening.to_csv(tables_dir / "screening_summary.csv", index=False)

    by_k = (
        df.assign(primary_status=reason)
        .groupby(["n_regulators", "primary_status"], observed=True)
        .size().rename("count").reset_index()
    )
    by_k.to_csv(tables_dir / "screening_by_regulator_count.csv", index=False)

    # Model overview.
    model_rows = []
    for name, g in df.groupby("model_name", sort=True):
        targets = set(g["target"].astype(str))
        regs = set()
        for value in g["regulators"]:
            regs.update(parse_jsonish(value, default=[]))
        variables = targets | regs
        model_rows.append({
            "model_name": name,
            "author": g["author"].iloc[0],
            "year": int(g["year"].iloc[0]),
            "n_equations": len(g),
            "n_variables": len(variables),
            "n_inputs": len(variables - targets),
            "n_pattern_eligible": int(g["is_usable_pattern_search"].sum()),
            "all_dynamical_eligible": bool(g["is_usable_dynamical_analysis"].all()),
            "exact_dynamics_eligible": bool(len(variables) <= 23 and g["is_usable_dynamical_analysis"].all()),
        })
    pd.DataFrame(model_rows).to_csv(
        tables_dir / "model_overview.csv", index=False)

    return screening


def canonicalize_biological(df, canonicalizer, tables_dir):
    usable = df[df["is_usable_pattern_search"]].copy()
    a_vals, i_vals, canonical = [], [], []
    for _, row in usable.iterrows():
        a, i = mapping_counts(row["mapping"])
        if a + i != int(row["n_regulators"]):
            raise RuntimeError(
                f"Sign count mismatch for {row['model_name']}:{row['target']}")
        a_vals.append(a)
        i_vals.append(i)
        canonical.append(canonicalizer.canonicalize_pattern(
            str(row["substitution"]), a, i))
    usable["a"] = a_vals
    usable["i"] = i_vals
    usable["k"] = usable["n_regulators"].astype(int)
    usable["canonical_pattern"] = canonical

    group_cols = ["k", "a", "i", "canonical_pattern"]
    counts = usable.groupby(group_cols).size().rename(
        "occurrences").reset_index()
    first = usable.drop_duplicates(group_cols).copy()
    first = first.merge(counts, on=group_cols, how="left")

    keep_cols = group_cols + ["occurrences", "model_name", "target"] + METRICS
    unique = first[keep_cols].sort_values(
        ["k", "a", "i", "canonical_pattern"]).reset_index(drop=True)
    unique.to_csv(
        tables_dir / "unique_canonical_biological_functions.csv", index=False)

    assignment_cols = ["model_name", "author", "number_in_year",
                       "year", "target", "k", "a", "i", "canonical_pattern"]
    usable[assignment_cols].to_csv(
        tables_dir / "equation_canonical_assignments.csv", index=False)

    class_counts = usable.groupby(["k", "a", "i"]).agg(
        equation_occurrences=("target", "size"),
        unique_canonical_functions=("canonical_pattern", "nunique"),
    ).reset_index()
    class_counts.to_csv(
        tables_dir / "biological_class_counts.csv", index=False)
    return usable, unique, class_counts


def compute_rule_and_exhaustive(unique, exhaustive, tables_dir):
    rule_rows = []
    class_rows = []
    exhaustive_rows = []

    for (k, a, i), g in unique.groupby(["k", "a", "i"], sort=True):
        k, a, i = int(k), int(a), int(i)
        patterns = list(g["canonical_pattern"])
        truth = {p: pattern_truth(p, a, i) for p in patterns}
        N = len(patterns)
        theory = theoretical_lower_bound(truth.values())

        rule_truths = [translation_truth(r, a, i) for r in range(8)]
        rule_metrics = [boolean_metrics(rt, k) for rt in rule_truths]
        rule_means = []

        for (_, prow), p in zip(g.iterrows(), patterns):
            ftruth = truth[p]
            for r, rname in enumerate(RULE_NAMES):
                d = hamming_distance(ftruth, rule_truths[r])
                rec = {
                    "k": k, "a": a, "i": i, "N": N,
                    "canonical_pattern": p,
                    "rule": rname,
                    "distance": d,
                }
                for metric in METRICS:
                    orig = float(prow[metric])
                    trans = float(rule_metrics[r][metric])
                    rec[f"original_{metric}"] = orig
                    rec[f"translated_{metric}"] = trans
                    rec[f"delta_{metric}"] = trans - orig
                    rec[f"abs_delta_{metric}"] = abs(trans - orig)
                rule_rows.append(rec)

        tmp = pd.DataFrame([x for x in rule_rows if x["k"]
                           == k and x["a"] == a and x["i"] == i])
        for rname in RULE_NAMES:
            vals = tmp.loc[tmp["rule"] == rname, "distance"].to_numpy()
            q = quantiles(vals)
            rule_means.append(q["mean"])

        class_rec = {"k": k, "a": a, "i": i, "N": N, "theory": theory}
        for rname, mean in zip(RULE_NAMES, rule_means):
            class_rec[rname] = mean
        class_rec["best_of_8"] = min(rule_means)
        class_rec["best_rules"] = ";".join(RULE_NAMES[j] for j, val in enumerate(
            rule_means) if np.isclose(val, min(rule_means), atol=1e-12))

        if (k, a, i) in exhaustive:
            edf = exhaustive[(k, a, i)].copy()
            denom = N * (2 ** k)
            dvals_int = edf["disagreements"].to_numpy(dtype=np.int64)
            dvals = dvals_int.astype(float) / denom
            eq = quantiles(dvals)
            exh_min = eq["min"]
            class_rec["exhaustive_min"] = exh_min
            class_rec["exhaustive_minus_theory"] = exh_min - theory
            class_rec["best8_minus_exhaustive"] = class_rec["best_of_8"] - exh_min
            class_rec["candidate_count"] = len(dvals)
            class_rec["n_exhaustive_minimizers"] = int(
                np.isclose(dvals, exh_min, atol=1e-12).sum())

            # Rule rank and percentile within exhaustive candidate space.
            distinct_disagreements = np.unique(dvals_int)
            for rname, score in zip(RULE_NAMES, rule_means):
                score_disagreements = int(round(score * denom))
                better = int(np.sum(dvals_int < score_disagreements))
                equal = int(np.sum(dvals_int == score_disagreements))
                distinct_better = int(
                    np.sum(distinct_disagreements < score_disagreements))
                class_rec[f"{rname}_rank"] = better + 1
                class_rec[f"{rname}_pct_better"] = 100 * \
                    better / len(dvals_int)
                class_rec[f"{rname}_distinct_rank"] = distinct_better + 1
                class_rec[f"{rname}_tie_count"] = equal

            best_score = class_rec["best_of_8"]
            best_disagreements = int(round(best_score * denom))
            better = int(np.sum(dvals_int < best_disagreements))
            class_rec["best8_rank"] = better + 1
            class_rec["best8_rank_gap"] = better
            class_rec["best8_pct_better"] = 100 * better / len(dvals_int)
            class_rec["best8_distinct_rank"] = int(
                np.sum(distinct_disagreements < best_disagreements)) + 1

            exhaustive_rows.append({
                "k": k, "a": a, "i": i, "N": N,
                "candidate_count": len(dvals),
                **eq,
                "n_minimizers": class_rec["n_exhaustive_minimizers"],
                "n_distinct_distance_values": len(distinct_disagreements),
            })
        class_rows.append(class_rec)

    rule_pattern = pd.DataFrame(rule_rows)
    class_summary = pd.DataFrame(class_rows).sort_values(
        ["k", "a", "i"]).reset_index(drop=True)
    exhaustive_summary = pd.DataFrame(exhaustive_rows).sort_values(
        ["k", "a", "i"]).reset_index(drop=True)
    rule_pattern.to_csv(
        tables_dir / "rule_to_biological_function_distances.csv", index=False)
    class_summary.to_csv(
        tables_dir / "class_translation_summary.csv", index=False)
    exhaustive_summary.to_csv(
        tables_dir / "exhaustive_distribution_by_class.csv", index=False)

    # Aggregate exhaustive candidate distributions by k and overall (candidate-level).
    pooled_rows = []
    for k in sorted({key[0] for key in exhaustive}):
        vals = np.concatenate([df["normalized_distance"].to_numpy(
            float) for key, df in exhaustive.items() if key[0] == k])
        pooled_rows.append(
            {"scope": f"k={k}", "candidate_count": len(vals), **quantiles(vals)})
    vals = np.concatenate([df["normalized_distance"].to_numpy(float)
                          for df in exhaustive.values()])
    pooled_rows.append(
        {"scope": "total", "candidate_count": len(vals), **quantiles(vals)})
    pd.DataFrame(pooled_rows).to_csv(
        tables_dir / "exhaustive_distribution_by_k_pooled.csv", index=False)

    # N-weighted and class-balanced aggregate of class-level benchmarks.
    aggregate = []
    cs = class_summary[class_summary["k"] <= 6].copy()
    for scope, gg in [(f"k={k}", cs[cs.k == k]) for k in sorted(cs.k.unique())] + [("total", cs)]:
        w = gg["N"].to_numpy(float)
        rec = {"scope": scope, "classes": len(gg), "N_total": int(gg.N.sum())}
        for col in ["theory", "exhaustive_min", "best_of_8", "best8_minus_exhaustive", "best8_pct_better"]:
            rec[f"N_weighted_{col}"] = float(np.average(gg[col], weights=w))
            rec[f"class_mean_{col}"] = float(gg[col].mean())
            rec[f"class_median_{col}"] = float(gg[col].median())
        aggregate.append(rec)
    pd.DataFrame(aggregate).to_csv(
        tables_dir / "translation_aggregate_by_k.csv", index=False)

    # Best fixed rule per k and overall, weighted by N (unique biological structures).
    fixed_rows = []
    for scope, gg in [(f"k={k}", class_summary[class_summary.k == k]) for k in sorted(class_summary.k.unique())] + [("total", class_summary)]:
        weights = gg.N.to_numpy(float)
        scores = {r: float(np.average(gg[r], weights=weights))
                  for r in RULE_NAMES}
        best = min(scores.values())
        for r, val in scores.items():
            fixed_rows.append({"scope": scope, "rule": r, "N_weighted_distance": val,
                              "is_best": np.isclose(val, best, atol=1e-12)})
    pd.DataFrame(fixed_rows).to_csv(
        tables_dir / "fixed_rule_summary.csv", index=False)

    return rule_pattern, class_summary, exhaustive_summary


def property_summaries(unique, rule_pattern, tables_dir):
    prop_rows = []
    for scope_name, g in [("all", unique)] + [(f"k={k}", unique[unique.k == k]) for k in sorted(unique.k.unique())]:
        for metric in METRICS:
            q = quantiles(g[metric].to_numpy(float))
            prop_rows.append(
                {"scope": scope_name, "metric": metric, "N": len(g), **q})
    pd.DataFrame(prop_rows).to_csv(
        tables_dir / "biological_property_summary.csv", index=False)

    delta_rows = []
    for rname, g in rule_pattern.groupby("rule"):
        for metric in METRICS:
            vals = g[f"delta_{metric}"].to_numpy(float)
            absvals = np.abs(vals)
            delta_rows.append({
                "rule": rname, "metric": metric, "N": len(vals),
                "mean_delta": float(vals.mean()),
                "median_delta": float(np.median(vals)),
                "mean_abs_delta": float(absvals.mean()),
                "median_abs_delta": float(np.median(absvals)),
            })
    pd.DataFrame(delta_rows).to_csv(
        tables_dir / "translation_property_changes.csv", index=False)

    corr_rows = []
    for metric in METRICS:
        rho, p = spearman_with_p(
            rule_pattern["distance"], rule_pattern[f"abs_delta_{metric}"])
        corr_rows.append({"metric": metric, "spearman_rho": rho,
                         "p_value": p, "N": len(rule_pattern)})
    pd.DataFrame(corr_rows).to_csv(
        tables_dir / "hamming_property_correlations.csv", index=False)


def make_figures(df, unique, rule_pattern, class_summary, exhaustive, tables_dir, figures_dir):
    plt.rcParams.update({"font.size": 9})

    # Screening flow/bar.
    screening = pd.read_csv(tables_dir / "screening_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    plot = screening[screening.category != "retained"]
    ax.bar(plot["category"], plot["count"])
    ax.set_ylabel("Number of equations")
    ax.set_xlabel("Primary exclusion reason")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures_dir / "exclusion_reasons.pdf", bbox_inches="tight")
    plt.close(fig)

    # Observed vs possible canonical space by k (k<=6).
    cc = pd.read_csv(tables_dir / "biological_class_counts.csv")
    rows = []
    for k in range(2, 7):
        observed = int(cc.loc[cc.k == k, "unique_canonical_functions"].sum())
        possible = int(sum(len(edf)
                       for key, edf in exhaustive.items() if key[0] == k))
        rows.append((k, observed, possible, 100 * observed / possible))
    cov = pd.DataFrame(
        rows, columns=["k", "observed", "possible", "coverage_percent"])
    cov.to_csv(tables_dir / "canonical_space_coverage_by_k.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(cov.k, cov.coverage_percent, marker="o")
    ax.set_yscale("log")
    ax.set_xticks(cov.k)
    ax.set_xlabel("Number of regulators, $k$")
    ax.set_ylabel("Observed canonical space (%)")
    fig.tight_layout()
    fig.savefig(figures_dir / "canonical_space_coverage.pdf",
                bbox_inches="tight")
    plt.close(fig)

    # Biological property distributions by k; one file per metric.
    for metric in METRICS:
        data = [unique.loc[unique.k == k, metric].to_numpy(
            float) for k in sorted(unique.k.unique())]
        labels = [str(k) for k in sorted(unique.k.unique())]
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_xlabel("Number of regulators, $k$")
        ax.set_ylabel(metric.replace("_", " "))
        fig.tight_layout()
        fig.savefig(
            figures_dir / f"property_{metric}.pdf", bbox_inches="tight")
        plt.close(fig)

    # Exhaustive distance distributions by class with best of 8 and theory.
    cs = class_summary[class_summary.k <= 6].copy()
    order = list(cs[["k", "a", "i"]].itertuples(index=False, name=None))
    data = [exhaustive[key]["normalized_distance"].to_numpy(
        float) for key in order]
    labels = [f"({k},{a},{i})" for k, a, i in order]
    y = np.arange(1, len(order)+1)
    fig, ax = plt.subplots(figsize=(7.2, 9.4))
    ax.boxplot(data, vert=False, positions=y, widths=0.6, showfliers=False)
    ax.scatter(cs["best_of_8"], y, marker="D", s=20, label="Best of eight")
    ax.scatter(cs["exhaustive_min"], y, marker="x",
               s=24, label="Exhaustive minimum")
    ax.scatter(cs["theory"], y, marker="+", s=30,
               label="Theoretical lower bound")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Average normalized Hamming distance")
    ax.set_ylabel("Class $(k,a,i)$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "exhaustive_distance_distributions.pdf",
                bbox_inches="tight")
    plt.close(fig)

    # Rule mean distance heatmap by class, k<=6.
    mat = cs[RULE_NAMES].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.1, 8.5))
    im = ax.imshow(mat, aspect="auto")
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels(RULE_NAMES, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(cs)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Permutation-invariant translation")
    ax.set_ylabel("Class $(k,a,i)$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean normalized Hamming distance")
    fig.tight_layout()
    fig.savefig(figures_dir / "rule_distance_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    # Rank/percentile heatmap.
    rank_cols = [f"{r}_pct_better" for r in RULE_NAMES]
    mat = cs[rank_cols].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.1, 8.5))
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(8))
    ax.set_xticklabels(RULE_NAMES, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(cs)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Permutation-invariant translation")
    ax.set_ylabel("Class $(k,a,i)$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Exhaustive candidates with smaller distance (%)")
    fig.tight_layout()
    fig.savefig(figures_dir / "rule_rank_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    # Individual biological-pattern distances to each rule, overall.
    data = [rule_pattern.loc[rule_pattern.rule == r,
                             "distance"].to_numpy(float) for r in RULE_NAMES]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.boxplot(data, tick_labels=RULE_NAMES, showfliers=False)
    ax.set_ylabel("Normalized Hamming distance")
    ax.set_xlabel("Permutation-invariant translation")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "rule_to_biological_distance_overall.pdf", bbox_inches="tight")
    plt.close(fig)

    # Absolute property changes.
    for metric in ["output_bias", "output_entropy", "normalized_nested_canalization_depth", "robustness"]:
        data = [rule_pattern.loc[rule_pattern.rule == r,
                                 f"abs_delta_{metric}"].to_numpy(float) for r in RULE_NAMES]
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.boxplot(data, tick_labels=RULE_NAMES, showfliers=False)
        ax.set_ylabel(f"Absolute change in {metric.replace('_', ' ')}")
        ax.set_xlabel("Permutation-invariant translation")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(
            figures_dir / f"property_change_{metric}.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=Path("data/biological_equations.tsv"))
    ap.add_argument("--distances", type=Path,
                    default=Path("data/all_distances.zip"))
    ap.add_argument("--canonicalizer", type=Path,
                    default=Path("analysis/canonicalize_biological_patterns.py"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables_dir = args.out / "tables"
    figures_dir = args.out / "figures"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    df = pd.read_csv(args.data, sep="\t")
    canonicalizer = load_canonicalizer(args.canonicalizer)
    exhaustive = read_exhaustive(args.distances)

    make_screening_tables(df, tables_dir)
    usable, unique, class_counts = canonicalize_biological(
        df, canonicalizer, tables_dir)
    rule_pattern, class_summary, exhaustive_summary = compute_rule_and_exhaustive(
        unique, exhaustive, tables_dir)
    property_summaries(unique, rule_pattern, tables_dir)
    make_figures(df, unique, rule_pattern, class_summary,
                 exhaustive, tables_dir, figures_dir)

    print(f"Equations: {len(df):,}")
    print(f"Pattern-search eligible equations: {len(usable):,}")
    print(f"Unique canonical biological functions: {len(unique):,}")
    print(f"Classes: {class_counts.shape[0]}")


if __name__ == "__main__":
    main()
