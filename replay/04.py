#!/usr/bin/env python3
"""Replay the matched, curved, and heterogeneous examples in paper 04."""

from fractions import Fraction as F


def compensation(u, v, independent_term=False):
    state = u + 2 * v
    return (
        F("0.60") + state,
        F("0.35") + state**2 + (v if independent_term else 0),
        F("0.20") + 2 * state + state**3,
    )


def subtract(first, second):
    return tuple(a - b for a, b in zip(first, second))


def minor(rows, first, second):
    a, b = rows[first]
    c, d = rows[second]
    return a * d - b * c


def finite_difference_rows(step, independent_term=False):
    along_u = subtract(compensation(step, 0, independent_term), compensation(-step, 0, independent_term))
    along_v = subtract(compensation(0, step, independent_term), compensation(0, -step, independent_term))
    return tuple((du / (2 * step), dv / (2 * step)) for du, dv in zip(along_u, along_v))


def outer(first, second):
    return tuple(tuple(a * b for b in second) for a in first)


def main():
    print("Analytical illustrations. No biological data.")
    baseline = compensation(0, 0)
    exact_scalar_gradient = ((1, 2), (0, 0), (2, 4))
    for step in (F("0.10"), F("0.05")):
        forward = tuple(zip(subtract(compensation(step, 0), baseline), subtract(compensation(0, step), baseline)))
        forward_minor = minor(forward, 0, 1)
        assert forward_minor == 2 * step**3
        centered = finite_difference_rows(step)
        curvature_minor = minor(centered, 0, 2)
        assert curvature_minor == 6 * step**2
        two_state_minor = minor(finite_difference_rows(step, independent_term=True), 0, 1)
        assert two_state_minor == 1
        derivative_error = subtract(centered[2], exact_scalar_gradient[2])
        assert derivative_error == (step**2, 8 * step**2)
        print(f"Step {float(step):.2f}. Forward minor {float(forward_minor):.5f}.")
        print(f"  Centered curvature minor {float(curvature_minor):.3f}.")
        print(f"  Centered two-state minor {float(two_state_minor):.3f}.")

    setting_a, setting_b = (F("0.10"), 0), (0, F("0.05"))
    matched = compensation(*setting_a)
    assert matched == compensation(*setting_b) == (F("0.70"), F("0.36"), F("0.401"))
    print("Exact reference match. Scalar task thresholds " + ", ".join(f"{float(x):.3f}" for x in matched) + ".")
    task_a = compensation(*setting_a, independent_term=True)[1]
    task_b = compensation(*setting_b, independent_term=True)[1]
    assert task_b - task_a == F("0.05")
    print(f"Two-state model. Matched settings differ by {float(task_b-task_a):.3f} on task 2.")

    first_type = outer((2, 0), (1, 0))
    second_type = outer((0, 2), (0, 1))
    pool = tuple(tuple(F(a + b, 2) for a, b in zip(row_a, row_b)) for row_a, row_b in zip(first_type, second_type))
    assert minor(first_type, 0, 1) == minor(second_type, 0, 1) == 0
    assert pool == ((1, 0), (0, 1)) and minor(pool, 0, 1) == 1
    print("Heterogeneous example. Individual-type determinants 0 and 0. Pooled determinant 1.")


if __name__ == "__main__":
    main()
