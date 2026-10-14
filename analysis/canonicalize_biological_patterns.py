from __future__ import annotations

import re
from collections import defaultdict
from itertools import permutations
from pathlib import Path


# ============================================================
# Paths
# ============================================================

INPUT_DIR = Path("data/unique_patterns")
OUTPUT_DIR = Path("data/biological_canonical_patterns")

# Expected input filename format:
#   unique_patterns_k_4_a2_i2.txt
FILENAME_RE = re.compile(
    r"^unique_patterns_k_(?P<k>\d+)_a(?P<a>\d+)_i(?P<i>\d+)\.txt$"
)


# ============================================================
# Basic utilities
# ============================================================

def _iter_set_bit_indices(mask: int):
    """Yield the indices of set bits in an integer."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _terms_from_antichain(antichain: int) -> tuple[int, ...]:
    """
    Return the subset masks occurring in an antichain.

    Bit s of 'antichain' is set when subset mask s is one
    minimal true term.
    """
    return tuple(_iter_set_bit_indices(antichain))


# ============================================================
# DNF parsing
# ============================================================

def _strip_outer_parentheses(text: str) -> str:
    """Remove parentheses only when they enclose the whole expression."""
    text = text.strip()

    while text.startswith("(") and text.endswith(")"):
        depth = 0
        encloses_entire_expression = True

        for pos, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and pos != len(text) - 1:
                    encloses_entire_expression = False
                    break

        if encloses_entire_expression and depth == 0:
            text = text[1:-1].strip()
        else:
            break

    return text


def _split_top_level(text: str, separator: str) -> list[str]:
    """Split at 'separator' only when not inside parentheses."""
    parts = []
    depth = 0
    start = 0

    for pos, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(text[start:pos].strip())
            start = pos + 1

    parts.append(text[start:].strip())
    return parts


def _pattern_to_antichain(
    pattern: str,
    n_non_negated: int,
    n_negated: int,
) -> int:
    """
    Parse a biological DNF pattern into the same compact antichain
    representation used by the exhaustive generator.

    Activators occupy variable indices:
        0, ..., A-1

    Inhibitors occupy:
        A, ..., A+I-1

    Exact duplicate terms are removed. Terms that are strict supersets
    of another term are also removed, because only minimal true terms
    belong to the antichain representation.
    """
    pattern = _strip_outer_parentheses(pattern.strip())

    if pattern == "0":
        return 0

    if pattern == "1":
        # The empty subset is the unique minimal true term.
        return 1

    term_masks: set[int] = set()

    for term_text in _split_top_level(pattern, "|"):
        term_text = _strip_outer_parentheses(term_text)

        if not term_text:
            raise ValueError(f"Empty DNF term in pattern: {pattern!r}")

        term_mask = 0

        for literal_text in _split_top_level(term_text, "&"):
            literal_text = _strip_outer_parentheses(literal_text)

            activator_match = re.fullmatch(r"a_(\d+)", literal_text)
            if activator_match:
                index = int(activator_match.group(1))

                if not 1 <= index <= n_non_negated:
                    raise ValueError(
                        f"Activator {literal_text!r} is outside the expected "
                        f"range a_1,...,a_{n_non_negated} in {pattern!r}."
                    )

                variable = index - 1
                term_mask |= 1 << variable
                continue

            inhibitor_match = re.fullmatch(r"!i_(\d+)", literal_text)
            if inhibitor_match:
                index = int(inhibitor_match.group(1))

                if not 1 <= index <= n_negated:
                    raise ValueError(
                        f"Inhibitor {literal_text!r} is outside the expected "
                        f"range !i_1,...,!i_{n_negated} in {pattern!r}."
                    )

                variable = n_non_negated + index - 1
                term_mask |= 1 << variable
                continue

            raise ValueError(
                f"Unexpected literal {literal_text!r} in pattern {pattern!r}."
            )

        term_masks.add(term_mask)

    # Keep only inclusion-minimal terms.
    #
    # If U subset T, then T is absorbed in a monotone DNF:
    #
    #     U | (U & ...) = U
    #
    minimal_terms = {
        term
        for term in term_masks
        if not any(
            other != term and (other & term) == other
            for other in term_masks
        )
    }

    antichain = 0
    for term in minimal_terms:
        antichain |= 1 << term

    return antichain


# ============================================================
# Exact canonicalization used by the exhaustive generator
# ============================================================

def _refine_variable_classes(
    terms: tuple[int, ...],
    n_non_negated: int,
    n_negated: int,
):
    """
    Partition variables into structurally distinguishable classes.

    """
    n = n_non_negated + n_negated

    # 0 = activator, 1 = inhibitor
    colors = (
        [0] * n_non_negated
        + [1] * n_negated
    )

    while True:
        unique_colors = sorted(set(colors))

        color_to_index = {
            color: index
            for index, color in enumerate(unique_colors)
        }

        n_colors = len(unique_colors)

        # Structural signature of every term.
        term_profiles = []

        for term in terms:
            counts = [0] * n_colors

            for variable in _iter_set_bit_indices(term):
                counts[color_to_index[colors[variable]]] += 1

            term_profiles.append(tuple(counts))

        # Structural signature of every variable.
        incident_profiles = [[] for _ in range(n)]

        for term, profile in zip(terms, term_profiles):
            for variable in _iter_set_bit_indices(term):
                incident_profiles[variable].append(profile)

        signatures = []

        for variable in range(n):
            signatures.append(
                (
                    colors[variable],
                    tuple(sorted(incident_profiles[variable])),
                )
            )

        unique_signatures = sorted(set(signatures))

        signature_to_color = {
            signature: index
            for index, signature in enumerate(unique_signatures)
        }

        new_colors = [
            signature_to_color[signature]
            for signature in signatures
        ]

        if new_colors == colors:
            break

        colors = new_colors

    cells = defaultdict(list)

    for variable, color in enumerate(colors):
        cells[color].append(variable)

    activator_cells = []
    inhibitor_cells = []

    for color in sorted(cells):
        cell = cells[color]

        if cell[0] < n_non_negated:
            activator_cells.append(cell)
        else:
            inhibitor_cells.append(cell)

    return activator_cells, inhibitor_cells


def _canonicalize_antichain(
    antichain: int,
    n_non_negated: int,
    n_negated: int,
) -> int:
    """
    Return the same canonical representative as the exhaustive generator,
    modulo independent activator and inhibitor permutations S_A x S_I.
    """
    terms = _terms_from_antichain(antichain)
    n = n_non_negated + n_negated

    activator_cells, inhibitor_cells = _refine_variable_classes(
        terms,
        n_non_negated,
        n_negated,
    )

    groups = []

    next_target = 0

    for cell in activator_cells:
        targets = tuple(
            range(
                next_target,
                next_target + len(cell),
            )
        )
        groups.append((tuple(cell), targets))
        next_target += len(cell)

    next_target = n_non_negated

    for cell in inhibitor_cells:
        targets = tuple(
            range(
                next_target,
                next_target + len(cell),
            )
        )
        groups.append((tuple(cell), targets))
        next_target += len(cell)

    mapping = list(range(n))
    best = None

    def search(group_index: int):
        nonlocal best

        if group_index == len(groups):
            transformed_antichain = 0

            for term in terms:
                transformed_term = 0

                for old_variable in _iter_set_bit_indices(term):
                    transformed_term |= 1 << mapping[old_variable]

                transformed_antichain |= 1 << transformed_term

            if best is None or transformed_antichain < best:
                best = transformed_antichain

            return

        source_variables, targets = groups[group_index]

        for target_permutation in permutations(targets):
            for source, target in zip(
                source_variables,
                target_permutation,
            ):
                mapping[source] = target

            search(group_index + 1)

    search(0)

    assert best is not None
    return best


# ============================================================
# Convert canonical antichain back to pattern text
# ============================================================

def _antichain_to_pattern(
    antichain: int,
    n_non_negated: int,
    n_negated: int,
) -> str:
    """
    Format the canonical antichain like the exhaustive generator.
    """
    if antichain == 0:
        return "0"

    # The singleton antichain containing the empty subset is constant 1.
    if antichain == 1:
        return "1"

    terms = _terms_from_antichain(antichain)
    formatted_terms = []

    for term in terms:
        literals = []

        for variable in range(n_non_negated):
            if term & (1 << variable):
                literals.append(f"a_{variable + 1}")

        for j in range(n_negated):
            variable = n_non_negated + j

            if term & (1 << variable):
                literals.append(f"!i_{j + 1}")

        expression = " & ".join(literals)

        if len(literals) > 1:
            expression = f"({expression})"

        formatted_terms.append(expression)

    return " | ".join(formatted_terms)


def canonicalize_pattern(
    pattern: str,
    n_non_negated: int,
    n_negated: int,
) -> str:
    """
    Canonicalize one biological DNF pattern using the same
    canonicalization rule as the exhaustive search.
    """
    antichain = _pattern_to_antichain(
        pattern,
        n_non_negated,
        n_negated,
    )

    canonical = _canonicalize_antichain(
        antichain,
        n_non_negated,
        n_negated,
    )

    return _antichain_to_pattern(
        canonical,
        n_non_negated,
        n_negated,
    )

# ============================================================
# Main
# ============================================================


def main():
    """
    Read all files in data/unique_patterns and write canonical biological
    pattern files to data/biological_canonical_patterns.

    Input lines are expected to have the form:

        <pattern>\t<count>

    Counts from rows that collapse to the same canonical pattern are
    aggregated internally. The output contains one canonical pattern per
    line, matching the format of the exhaustive pattern files.
    """
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    canonical_pattern_counts = defaultdict(lambda: defaultdict(int))
    matched_files = 0

    for input_file in sorted(INPUT_DIR.iterdir()):
        if not input_file.is_file():
            continue

        match = FILENAME_RE.fullmatch(input_file.name)
        if match is None:
            continue

        matched_files += 1

        k = int(match.group("k"))
        a = int(match.group("a"))
        i = int(match.group("i"))

        if a + i != k:
            raise ValueError(
                f"Inconsistent filename {input_file.name!r}: "
                f"k={k}, but a+i={a+i}."
            )

        key = (k, a, i)

        with input_file.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.rstrip("\n")

                if not line.strip():
                    continue

                try:
                    pattern, count_text = line.split("\t")
                except ValueError as exc:
                    raise ValueError(
                        f"{input_file}:{line_number}: expected "
                        f"'<pattern>\\t<count>', got {line!r}."
                    ) from exc

                count = int(count_text)

                canonical_pattern = canonicalize_pattern(
                    pattern,
                    n_non_negated=a,
                    n_negated=i,
                )

                canonical_pattern_counts[key][canonical_pattern] += count

    if matched_files == 0:
        raise FileNotFoundError(
            f"No files matching {FILENAME_RE.pattern!r} "
            f"were found in {INPUT_DIR}."
        )

    # Always overwrite the canonical outputs so that old files created
    # with the previous string-based canonicalization cannot survive.
    for (k, a, i), pattern_counts in sorted(
        canonical_pattern_counts.items()
    ):
        output_file = (
            OUTPUT_DIR
            / f"all_patterns_k{k}_a{a}_i{i}.txt"
        )

        # check if file already exists and warn the user
        if output_file.exists():
            print(f"Warning: {output_file} already exists. Skipping.")
            continue

        # Sort by the same canonical integer representation used by the
        # exhaustive generator.
        canonical_patterns = []

        for pattern in pattern_counts:
            antichain = _pattern_to_antichain(pattern, a, i)
            canonical_patterns.append((antichain, pattern))

        canonical_patterns.sort(key=lambda item: item[0])

        with output_file.open("w", encoding="utf-8") as handle:
            for _, pattern in canonical_patterns:
                handle.write(f"{pattern}\n")

        total_equations = sum(pattern_counts.values())

        print(
            f"k={k}, a={a}, i={i}: "
            f"{len(pattern_counts):,} canonical patterns "
            f"from {total_equations:,} equations -> {output_file}"
        )


if __name__ == "__main__":
    main()
