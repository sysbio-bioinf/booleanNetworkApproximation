from __future__ import annotations

import numpy as np

from common import translation_truth
from dynamics_analysis import local_translation_truth


def assert_equal_group(indices, a, i):
    first = translation_truth(indices[0], a, i)
    for idx in indices[1:]:
        assert np.array_equal(
            first, translation_truth(idx, a, i)), (indices, a, i)


def main():
    # No activators: T1=T3=T5=T7 = NOT(OR I); T2=T4=T6=T8 = NOT(AND I).
    for i in range(2, 11):
        assert_equal_group([0, 2, 4, 6], 0, i)
        assert_equal_group([1, 3, 5, 7], 0, i)

    # No inhibitors: T1=T2=T3=T4 = OR A; T5=T6=T7=T8 = AND A.
    for a in range(2, 11):
        assert_equal_group([0, 1, 2, 3], a, 0)
        assert_equal_group([4, 5, 6, 7], a, 0)

    # The equation-level and network-level constructors must instantiate the
    # same truth table for every regulator composition.
    for a in range(0, 5):
        for i in range(0, 5):
            if a + i < 2:
                continue
            activators = [f'a{j+1}' for j in range(a)]
            inhibitors = [f'i{j+1}' for j in range(i)]
            regulators = activators + inhibitors
            for rule_index in range(8):
                expected = translation_truth(rule_index, a, i)
                observed = local_translation_truth(
                    regulators, activators, inhibitors, rule_index)
                assert np.array_equal(expected, observed), (rule_index, a, i)

    print('Translation boundary-semantics checks passed.')


if __name__ == '__main__':
    main()
