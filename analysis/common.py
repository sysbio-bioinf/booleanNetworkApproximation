from __future__ import annotations

import ast
import json
import math
import re
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np

TOKEN = re.compile(r"\s*([A-Za-z_]\w*|[01]|[!&|()])")
NAME = re.compile(r"[A-Za-z_]\w*")

RULE_NAMES = [
    "A|C|I|", "A|C|I&", "A|C&I|", "A|C&I&",
    "A&C|I|", "A&C|I&", "A&C&I|", "A&C&I&",
]


def parse_jsonish(value, default=None):
    if default is None:
        default = []
    if value is None:
        return default
    if isinstance(value, (list, dict, tuple)):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    try:
        return json.loads(text)
    except Exception:
        return ast.literal_eval(text)


def compile_boolean_expression(expr: str):
    tokens = []
    pos = 0
    while pos < len(expr):
        match = TOKEN.match(expr, pos)
        if not match:
            if expr[pos:].strip():
                raise ValueError(f"Invalid syntax near {expr[pos:pos+20]!r}")
            break
        tokens.append(match.group(1))
        pos = match.end()
    if not tokens:
        raise ValueError("Empty Boolean expression")
    pyexpr = " ".join({"!": "not", "&": "and", "|": "or"}.get(t, t)
                      for t in tokens)
    tree = ast.parse(pyexpr, mode="eval")
    code = compile(tree, "<boolean-expression>", "eval")
    variables = tuple(sorted({t for t in tokens if NAME.fullmatch(t)}))
    return code, variables


def evaluate_compiled(code, values: dict[str, int]) -> int:
    return int(bool(eval(code, {"__builtins__": {}}, values)))


def pattern_truth(pattern: str, a: int, i: int) -> np.ndarray:
    """Truth vector in order a_1..a_a,i_1..i_i, lexicographic assignments."""
    code, _ = compile_boolean_expression(str(pattern))
    names = [f"a_{j+1}" for j in range(a)] + [f"i_{j+1}" for j in range(i)]
    out = []
    for bits in product((0, 1), repeat=a+i):
        out.append(evaluate_compiled(code, dict(zip(names, bits))))
    return np.asarray(out, dtype=np.uint8)


def translation_truth(rule_index: int, a: int, i: int) -> np.ndarray:
    """Truth vector of one of the eight simple translations.

    rule_index is 0..7 in RULE_NAMES order.  If one regulator group is
    absent, that clause and the between-group operator are removed.  Thus
    activator-only functions reduce to either OR(A) or AND(A), whereas
    inhibitor-only functions reduce to either NOT(OR(I)) or NOT(AND(I)).
    """
    act_and = rule_index >= 4
    inhibitor_and = rule_index % 2 == 1
    combine_and = rule_index in (2, 3, 6, 7)
    out = []
    for bits in product((0, 1), repeat=a+i):
        A = bits[:a]
        I = bits[a:]

        if a == 0:
            # No activator clause and no between-group operator.
            Iraw = int(all(I)) if inhibitor_and else int(any(I))
            val = 1 - Iraw
        elif i == 0:
            # No inhibitor clause and no between-group operator.
            val = int(all(A)) if act_and else int(any(A))
        else:
            Aagg = int(all(A)) if act_and else int(any(A))
            Iraw = int(all(I)) if inhibitor_and else int(any(I))
            Iagg = 1 - Iraw
            val = (Aagg & Iagg) if combine_and else (Aagg | Iagg)

        out.append(val)
    return np.asarray(out, dtype=np.uint8)


def hamming_distance(truth_a: np.ndarray, truth_b: np.ndarray) -> float:
    if truth_a.shape != truth_b.shape:
        raise ValueError("Truth vectors must have same shape")
    return float(np.mean(truth_a != truth_b))


def walsh_hadamard_spectrum(truth: np.ndarray) -> np.ndarray:
    spectrum = np.where(np.asarray(truth, dtype=np.uint8)
                        == 0, 1, -1).astype(np.int64)
    width = 1
    n = len(spectrum)
    while width < n:
        block = 2 * width
        for start in range(0, n, block):
            left = spectrum[start:start+width].copy()
            right = spectrum[start+width:start+block].copy()
            spectrum[start:start+width] = left + right
            spectrum[start+width:start+block] = left - right
        width = block
    return spectrum


def nested_canalization_depth(truth: np.ndarray, n: int) -> int:
    outputs = tuple(int(x) for x in truth)
    if n == 0:
        return 0

    def bit(row: int, idx: int) -> int:
        return (row >> (n - 1 - idx)) & 1

    @lru_cache(None)
    def depth(rows: tuple[int, ...], remaining: tuple[int, ...]) -> int:
        if len({outputs[row] for row in rows}) <= 1:
            return 0
        best = 0
        for idx in remaining:
            rest = tuple(j for j in remaining if j != idx)
            for value in (0, 1):
                canal = tuple(row for row in rows if bit(row, idx) == value)
                if canal and len({outputs[row] for row in canal}) == 1:
                    residual = tuple(
                        row for row in rows if bit(row, idx) != value)
                    best = max(best, 1 + depth(residual, rest))
        return best

    return depth(tuple(range(1 << n)), tuple(range(n)))


def boolean_metrics(truth: np.ndarray, n: int) -> dict[str, float]:
    truth = np.asarray(truth, dtype=np.uint8)
    p = float(truth.mean()) if len(truth) else 0.0
    if p <= 0.0 or p >= 1.0:
        entropy = 0.0
    else:
        entropy = -(p * math.log2(p) + (1-p) * math.log2(1-p))

    spectrum = walsh_hadamard_spectrum(truth)
    powers = spectrum.astype(float) ** 2
    total_power = float(powers.sum())
    if len(powers) <= 1 or total_power == 0:
        spectral_entropy = 0.0
    else:
        probs = powers[powers > 0] / total_power
        spectral_entropy = float(-(probs * np.log2(probs)
                                   ).sum() / math.log2(len(powers)))

    if len(powers) <= 1:
        spectral_flatness = 1.0
    elif np.any(powers == 0) or powers.mean() == 0:
        spectral_flatness = 0.0
    else:
        spectral_flatness = float(
            min(1.0, math.exp(float(np.log(powers).mean())) / float(powers.mean())))

    ncd = nested_canalization_depth(truth, n) / n if n else 0.0

    if n == 0:
        robustness = 1.0
    else:
        unchanged = 0
        total = len(truth) * n
        for row in range(len(truth)):
            for j in range(n):
                # truth-vector indexing is lexicographic; variable j is bit n-1-j.
                other = row ^ (1 << (n - 1 - j))
                unchanged += int(truth[row] == truth[other])
        robustness = unchanged / total

    return {
        "output_bias": p,
        "output_entropy": entropy,
        "spectral_entropy": spectral_entropy,
        "spectral_flatness": spectral_flatness,
        "normalized_nested_canalization_depth": float(ncd),
        "robustness": float(robustness),
    }


def mapping_counts(mapping_value) -> tuple[int, int]:
    mapping = parse_jsonish(mapping_value, default={})
    a = sum(str(k).startswith("a_") for k in mapping)
    i = sum(str(k).startswith("i_") for k in mapping)
    return a, i


def original_sign_groups(mapping_value) -> tuple[list[str], list[str]]:
    mapping = parse_jsonish(mapping_value, default={})
    activators = [v for k, v in mapping.items() if str(k).startswith("a_")]
    inhibitors = [v for k, v in mapping.items() if str(k).startswith("i_")]
    return activators, inhibitors


def theoretical_lower_bound(truth_vectors: Iterable[np.ndarray]) -> float:
    arr = np.vstack([np.asarray(v, dtype=np.uint8) for v in truth_vectors])
    n = arr.shape[0]
    ones = arr.sum(axis=0)
    disagreements = np.minimum(ones, n - ones).sum()
    return float(disagreements / arr.size)


def spearman_with_p(x, y):
    from scipy.stats import spearmanr
    res = spearmanr(x, y, nan_policy="omit")
    return float(res.statistic), float(res.pvalue)
