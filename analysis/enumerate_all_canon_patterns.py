from __future__ import annotations

from collections import defaultdict
from itertools import permutations
from math import factorial
from pathlib import Path

from tqdm.auto import tqdm


# Total numbers of monotone Boolean functions / antichains.
# Used only for the progress bar.
DEDEKIND = {
    1: 3,
    2: 6,
    3: 20,
    4: 168,
    5: 7_581,
    6: 7_828_354,
}


# Expected numbers of canonical, essential patterns
# modulo S_A x S_I.

EXPECTED_CANONICAL_COUNTS = {
    # n = 1
    (0, 1): 1,
    (1, 0): 1,

    # n = 2
    (0, 2): 2,
    (1, 1): 2,
    (2, 0): 2,

    # n = 3
    (0, 3): 5,
    (1, 2): 7,
    (2, 1): 7,
    (3, 0): 5,

    # n = 4
    (0, 4): 20,
    (1, 3): 38,
    (2, 2): 50,
    (3, 1): 38,
    (4, 0): 20,

    # n = 5
    (0, 5): 180,
    (1, 4): 542,
    (2, 3): 911,
    (3, 2): 911,
    (4, 1): 542,
    (5, 0): 180,

    # n = 6
    (0, 6): 16_143,
    (1, 5): 81_686,
    (2, 4): 190_832,
    (3, 3): 248_986,
    (4, 2): 190_832,
    (5, 1): 81_686,
    (6, 0): 16_143,
}


# ============================================================
# Utilities
# ============================================================

def _iter_set_bit_indices(mask: int):
    """
    Yield the indices of set bits in an integer.
    """
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _terms_from_antichain(antichain: int) -> tuple[int, ...]:
    """
    An antichain is stored as an integer whose bit s indicates
    whether subset s is a minimal true term.

    Return the subset masks occurring in the antichain.
    """
    return tuple(
        _iter_set_bit_indices(antichain)
    )


# ============================================================
# Generate all antichains
# ============================================================

def _build_compatibility_masks(n: int) -> list[int]:
    """
    For every non-empty subset S of {0,...,n-1}, construct a bit
    mask containing exactly those subsets T that are incomparable
    with S.

    Two subsets are incompatible in an antichain when:

        S subseteq T

    or

        T subseteq S

    """
    n_subsets = 1 << n

    compatibility = [0] * n_subsets

    for s in range(1, n_subsets):
        compatible = 0

        for t in range(1, n_subsets):

            s_subset_t = (s & t) == s
            t_subset_s = (s & t) == t

            if not s_subset_t and not t_subset_s:
                compatible |= 1 << t

        compatibility[s] = compatible

    return compatibility


def _generate_antichains(n: int):
    """
    Generate all antichains of non-empty subsets.

    Yields
    ------
    antichain : int
        Bit s is set when subset s is a minimal DNF term.

    variable_union : int
        OR of all subset masks in the antichain.

    """
    compatibility = _build_compatibility_masks(n)

    n_subsets = 1 << n

    # One bit for every non-empty subset.
    candidates = ((1 << n_subsets) - 1) & ~1

    def recurse(
        antichain: int,
        remaining: int,
        variable_union: int,
    ):
        # Every recursion node itself represents one antichain.
        yield antichain, variable_union

        while remaining:
            bit = remaining & -remaining
            subset = bit.bit_length() - 1

            # Remove this candidate. Because candidates are considered
            # in increasing order, every antichain is generated once.
            remaining ^= bit

            new_remaining = (
                remaining
                & compatibility[subset]
            )

            yield from recurse(
                antichain | bit,
                new_remaining,
                variable_union | subset,
            )

    yield from recurse(
        antichain=0,
        remaining=candidates,
        variable_union=0,
    )


# ============================================================
# Fast canonicalization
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

    # Initial colors encode polarity:
    #
    #   0 = activator
    #   1 = inhibitor
    #
    colors = (
        [0] * n_non_negated
        + [1] * n_negated
    )

    while True:

        unique_colors = sorted(set(colors))

        color_to_index = {
            color: index
            for index, color
            in enumerate(unique_colors)
        }

        n_colors = len(unique_colors)

        # --------------------------------------------------------
        # Structural signature of every term
        # --------------------------------------------------------

        term_profiles = []

        for term in terms:
            counts = [0] * n_colors

            for variable in _iter_set_bit_indices(term):
                counts[
                    color_to_index[
                        colors[variable]
                    ]
                ] += 1

            term_profiles.append(
                tuple(counts)
            )

        # --------------------------------------------------------
        # Structural signature of every variable
        # --------------------------------------------------------

        incident_profiles = [
            []
            for _ in range(n)
        ]

        for term, profile in zip(
            terms,
            term_profiles,
        ):
            for variable in _iter_set_bit_indices(term):
                incident_profiles[
                    variable
                ].append(profile)

        signatures = []

        for variable in range(n):
            signatures.append(
                (
                    colors[variable],
                    tuple(
                        sorted(
                            incident_profiles[variable]
                        )
                    ),
                )
            )

        unique_signatures = sorted(
            set(signatures)
        )

        signature_to_color = {
            signature: index
            for index, signature
            in enumerate(unique_signatures)
        }

        new_colors = [
            signature_to_color[signature]
            for signature in signatures
        ]

        if new_colors == colors:
            break

        colors = new_colors

    # ------------------------------------------------------------
    # Convert final colors into variable classes.
    # ------------------------------------------------------------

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
    Return an exact canonical representative modulo

        S_A x S_I

    where activators may only be permuted with activators and
    inhibitors only with inhibitors.

    The returned value is a compact integer encoding an
    antichain.
    """
    terms = _terms_from_antichain(
        antichain
    )

    n = (
        n_non_negated
        + n_negated
    )

    activator_cells, inhibitor_cells = (
        _refine_variable_classes(
            terms,
            n_non_negated,
            n_negated,
        )
    )

    # ------------------------------------------------------------
    # Assign deterministic target label blocks to structural cells.
    #
    # ------------------------------------------------------------

    groups = []

    next_target = 0

    for cell in activator_cells:
        targets = tuple(
            range(
                next_target,
                next_target + len(cell),
            )
        )

        groups.append(
            (tuple(cell), targets)
        )

        next_target += len(cell)

    next_target = n_non_negated

    for cell in inhibitor_cells:
        targets = tuple(
            range(
                next_target,
                next_target + len(cell),
            )
        )

        groups.append(
            (tuple(cell), targets)
        )

        next_target += len(cell)

    mapping = list(range(n))

    best = None

    # ------------------------------------------------------------
    # Evaluate remaining permutations recursively.
    # ------------------------------------------------------------

    def search(group_index: int):
        nonlocal best

        if group_index == len(groups):

            transformed_antichain = 0

            for term in terms:
                transformed_term = 0

                for old_variable in _iter_set_bit_indices(
                    term
                ):
                    transformed_term |= (
                        1
                        << mapping[old_variable]
                    )

                transformed_antichain |= (
                    1 << transformed_term
                )

            if (
                best is None
                or transformed_antichain < best
            ):
                best = transformed_antichain

            return

        source_variables, targets = (
            groups[group_index]
        )

        for target_permutation in permutations(
            targets
        ):
            for source, target in zip(
                source_variables,
                target_permutation,
            ):
                mapping[source] = target

            search(group_index + 1)

    search(0)

    return best


# ============================================================
# Convert canonical antichain to expression string
# ============================================================

def _antichain_to_pattern(
    antichain: int,
    n_non_negated: int,
    n_negated: int,
) -> str:
    """
    Convert the compact canonical antichain into the same general
    expression style
    """
    terms = _terms_from_antichain(
        antichain
    )

    formatted_terms = []

    for term in terms:
        literals = []

        for variable in range(n_non_negated):
            if term & (1 << variable):
                literals.append(
                    f"a_{variable + 1}"
                )

        for j in range(n_negated):
            variable = (
                n_non_negated + j
            )

            if term & (1 << variable):
                literals.append(
                    f"!i_{j + 1}"
                )

        expression = " & ".join(
            literals
        )

        if len(literals) > 1:
            expression = (
                f"({expression})"
            )

        formatted_terms.append(
            expression
        )

    return " | ".join(
        formatted_terms
    )


# ============================================================
# Public function
# ============================================================

def write_all_canonical_patterns(
    n_non_negated: int,
    n_negated: int,
    output_file: str | Path,
    verify_count: bool = True,
) -> int:
    """
    Enumerate and write every canonical, non-constant,
    non-degenerate unate Boolean pattern for the requested
    polarity composition.

    Parameters
    ----------
    n_non_negated
        Number A of activating/non-negated regulators.

    n_negated
        Number I of inhibiting/negated regulators.

    output_file
        Destination text file. One canonical pattern is written
        per line.

    verify_count
        If True, compare the final number against the known exact
        count C(A,I) for n <= 6.

    Returns
    -------
    int
        Number of canonical patterns written.

    """
    A = n_non_negated
    I = n_negated
    n = A + I

    if A < 0 or I < 0:
        raise ValueError(
            "Numbers of regulators must be non-negative."
        )

    if n < 1:
        raise ValueError(
            "At least one regulator is required."
        )

    if n > 6:
        raise ValueError(
            "This generator is restricted to "
            "A + I <= 6."
        )

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    full_variable_mask = (
        (1 << n) - 1
    )

    # We exclude the singleton antichain containing the empty
    # subset, so the enumerator visits M(n)-1 antichains.
    n_candidates = (
        DEDEKIND[n] - 1
    )

    # Only canonical representatives are retained.

    seen_canonical = set()

    checked = 0
    progress_batch = 10_000

    with output_file.open(
        "w",
        encoding="utf-8",
        buffering=1024 * 1024,
    ) as out:

        with tqdm(
            total=n_candidates,
            desc=f"A={A}, I={I}",
            unit="antichain",
            mininterval=0.5,
        ) as progress:

            for (
                antichain,
                variable_union,
            ) in _generate_antichains(n):

                checked += 1

                # ----------------------------------------------
                # Non-degeneracy / essential-variable test
                #
                # For a monotone function represented by its
                # minimal true terms, every variable is essential
                # iff every variable occurs in at least one term.
                # ----------------------------------------------

                if (
                    variable_union
                    == full_variable_mask
                ):
                    canonical = (
                        _canonicalize_antichain(
                            antichain,
                            A,
                            I,
                        )
                    )

                    if canonical not in seen_canonical:

                        seen_canonical.add(
                            canonical
                        )

                        out.write(
                            _antichain_to_pattern(
                                canonical,
                                A,
                                I,
                            )
                        )

                        out.write("\n")

                # Batch progress updates to avoid making tqdm a
                # bottleneck when n=6.
                if (
                    checked
                    % progress_batch
                    == 0
                ):
                    progress.update(
                        progress_batch
                    )

                    progress.set_postfix(
                        canonical=len(
                            seen_canonical
                        ),
                        refresh=False,
                    )

            remainder = (
                checked
                % progress_batch
            )

            if remainder:
                progress.update(
                    remainder
                )

            progress.set_postfix(
                canonical=len(
                    seen_canonical
                )
            )

    n_found = len(
        seen_canonical
    )

    # ------------------------------------------------------------
    # Automatic validation against the theoretical C(A,I).
    # ------------------------------------------------------------

    if verify_count:
        expected = (
            EXPECTED_CANONICAL_COUNTS[
                (A, I)
            ]
        )

        if n_found != expected:
            raise RuntimeError(
                "Canonical enumeration failed validation: "
                f"A={A}, I={I}, "
                f"found {n_found:,}, "
                f"expected {expected:,}."
            )

    print(
        f"Wrote {n_found:,} canonical patterns "
        f"to {output_file}"
    )

    return n_found


for k in range(2, 7):
    for n_non_negated in range(0, k+1):
        n_negated = k - n_non_negated
        write_all_canonical_patterns(
            n_non_negated=n_non_negated,
            n_negated=n_negated,
            output_file=f"data/exhaustive_canonical_patterns/all_patterns_k{k}_a{n_non_negated}_i{n_negated}.txt",
        )
