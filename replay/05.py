"""Replay sharp bounds for the paired consciousness marker examples."""

from fractions import Fraction
from itertools import combinations


ZERO = Fraction(0)
ONE = Fraction(1)
OUTCOMES = tuple(Fraction(i, 100) for i in (66, 2, 3, 29))
MARKER_A = (ZERO, ZERO, ONE, ONE)
MARKER_B = (ZERO, ONE, ZERO, ONE)
BOTH = (ZERO, ZERO, ZERO, ONE)
MARGINAL_CAP = Fraction(35, 100)
JOINT_CAP = Fraction(27, 100)
JOINT_SENSITIVITY_CAP = Fraction(55, 100)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def unique_intersection(boundaries):
    """Return the intersection of independent active constraints."""
    matrix = [list(row) + [limit] for row, limit in boundaries]
    size = len(matrix)
    for column in range(size):
        pivot = next((i for i in range(column, size) if matrix[i][column]), None)
        if pivot is None:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        scale = matrix[column][column]
        matrix[column] = [entry / scale for entry in matrix[column]]
        for row in range(size):
            if row == column or matrix[row][column] == 0:
                continue
            scale = matrix[row][column]
            matrix[row] = [value - scale * pivot_value
                           for value, pivot_value in zip(matrix[row], matrix[column])]
    return tuple(row[-1] for row in matrix)


def prevalence_vertices(joint_false_positive_cap):
    """Enumerate the 4-D polytope of positive-class population masses."""
    size = len(OUTCOMES)
    inequalities = []
    for i, observed in enumerate(OUTCOMES):
        unit = tuple(ONE if i == j else ZERO for j in range(size))
        inequalities.append((tuple(-entry for entry in unit), ZERO))
        inequalities.append((unit, observed))

    for event in (MARKER_A, MARKER_B):
        minimum_sensitivity = Fraction(3, 4)
        inequalities.append((tuple(minimum_sensitivity - entry for entry in event), ZERO))
    inequalities.append((tuple(entry - JOINT_SENSITIVITY_CAP for entry in BOTH), ZERO))

    # Negative mass for each pattern equals observed mass minus positive mass.
    for event, cap in ((MARKER_A, MARGINAL_CAP), (MARKER_B, MARGINAL_CAP),
                       (BOTH, joint_false_positive_cap)):
        inequalities.append((tuple(cap - entry for entry in event), cap - dot(event, OUTCOMES)))

    vertices = set()
    for active in combinations(inequalities, size):
        vertex = unique_intersection(active)
        if vertex is not None and all(dot(row, vertex) <= limit for row, limit in inequalities):
            vertices.add(vertex)
    return vertices


def check_pairs():
    vertices = prevalence_vertices(JOINT_CAP)
    assert (min(map(sum, vertices)), max(map(sum, vertices))) == (Fraction(1, 14), Fraction(1, 10))

    unpaired_witness = tuple(Fraction(i, 100) for i in (62, 6, 7, 25))
    for marker in (MARKER_A, MARKER_B):
        assert dot(marker, unpaired_witness) == dot(marker, OUTCOMES) <= MARGINAL_CAP
    assert dot(BOTH, unpaired_witness) <= JOINT_CAP

    positive_law = tuple(Fraction(i, 100) for i in (5, 20, 20, 55))
    for prevalence in (Fraction(1, 14), Fraction(6, 70), Fraction(1, 10)):
        residual = tuple(q - prevalence * s for q, s in zip(OUTCOMES, positive_law))
        assert all(mass >= 0 for mass in residual)
        assert sum(residual) == 1 - prevalence
        for marker in (MARKER_A, MARKER_B):
            assert dot(marker, residual) / (1 - prevalence) <= MARGINAL_CAP
        assert dot(BOTH, residual) / (1 - prevalence) <= JOINT_CAP

    independent_cap = MARGINAL_CAP ** 2
    assert (OUTCOMES[3] - independent_cap) / (JOINT_SENSITIVITY_CAP - independent_cap) == Fraction(67, 171)
    # Even this relaxation of actual independence is already infeasible.
    assert not prevalence_vertices(independent_cap)


def check_state_switch():
    switch_mass = (OUTCOMES[3] - JOINT_CAP) / (ONE - JOINT_CAP)
    assert switch_mass == Fraction(2, 73)
    switchers = (ZERO, ZERO, ZERO, switch_mass)
    stable = tuple(q - w for q, w in zip(OUTCOMES, switchers))
    assert all(mass >= 0 for mass in stable)
    assert dot(BOTH, stable) / sum(stable) == JOINT_CAP
    assert dot(MARKER_A, OUTCOMES) <= MARGINAL_CAP
    assert dot(MARKER_B, stable) / sum(stable) <= MARGINAL_CAP
    assert dot(MARKER_B, switchers) / sum(switchers) == ONE
    assert JOINT_CAP + (ONE - JOINT_CAP) * (switch_mass - Fraction(1, 1000)) < OUTCOMES[3]


def check_single_marker_and_coverage_examples():
    observed = Fraction(30, 100)
    lower = (observed - Fraction(20, 100)) / Fraction(70, 100)
    upper = (observed - Fraction(5, 100)) / Fraction(65, 100)
    assert (lower, upper) == (Fraction(1, 7), Fraction(5, 13))
    assert Fraction(5, 100) + Fraction(65, 100) * Fraction(30, 100) == Fraction(245, 1000)
    covered_positive_rate = Fraction(1, 10)
    assert (observed - covered_positive_rate) / (ONE - covered_positive_rate) == Fraction(2, 9)


if __name__ == "__main__":
    check_single_marker_and_coverage_examples()
    check_pairs()
    check_state_switch()
    print("05 verified exact paired bounds [1/14, 1/10], an unpaired zero-prevalence witness,")
    print("incompatibility under independence, and the exact state-switching threshold 2/73.")
