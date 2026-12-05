#!/usr/bin/env python3
"""Replay the identification examples in paper 02 without dependencies."""

from fractions import Fraction
from itertools import product
from math import exp, isclose, log, log1p


def logistic(value):
    return 1 / (1 + exp(-value))


def logit(probability):
    return log(probability) - log1p(-probability)


def completion_bounds(right, left, error):
    return max(0, right - error), min(1, 1 - left + error)


def check_finite_allocations(trials):
    count_vectors = [
        (right, left, trials - right - left)
        for right in range(trials + 1)
        for left in range(trials - right + 1)
    ]
    cases = 0
    for observed in count_vectors:
        for errors in range(trials + 1):
            completions = []
            for candidate in count_vectors:
                # Half the L1 distance is the fewest labels that must change.
                required_changes = sum(abs(x - y) for x, y in zip(observed, candidate)) // 2
                if required_changes <= errors:
                    right, _, unresolved = candidate
                    completions.extend(range(right, right + unresolved + 1))
            extreme = (Fraction(min(completions), trials), Fraction(max(completions), trials))
            prediction = completion_bounds(
                Fraction(observed[0], trials),
                Fraction(observed[1], trials),
                Fraction(errors, trials),
            )
            assert extreme == prediction
            cases += 1
    return cases


def main():
    grid = (-1, 0, 1)
    print("Analytical illustration. No biological data.")
    print("Rows: feeding direction left, balanced, right.")
    print("Columns: cleaner arm left, balanced deposits, cleaner arm right.")
    for history in grid:
        print("  " + "  ".join(f"{logistic(0.7 * history + 1.1 * trace):.3f}" for trace in grid))

    mirrored = (-4, -1, 0, 2, 4)
    for concordant, conflicting in product(mirrored, repeat=2):
        history = (concordant + conflicting) / 2
        trace = (concordant - conflicting) / 2
        assert (history + trace, history - trace, -history + trace, -history - trace) == (
            concordant, conflicting, -conflicting, -concordant
        )
    print("Mirror identity matches all 25 illustrative pairs.")

    additive_log_odds = 0.7 - 1.1
    right_underlying = logistic(additive_log_odds)
    right_observed, left_observed = right_underlying / 2, 1 - right_underlying
    observed_deviation = log(right_observed / left_observed) - additive_log_odds
    assert isclose(observed_deviation, log(0.5))
    print(f"Selective delay. Observed interaction {observed_deviation:.3f} log-odds units.")
    for error in (0.0, 0.02):
        lower, upper = completion_bounds(right_observed, left_observed, error)
        assert lower <= right_underlying <= upper
        deviation_lower = logit(lower) - additive_log_odds
        deviation_upper = logit(upper) - additive_log_odds
        assert deviation_lower <= 0 <= deviation_upper
        print(f"Error budget {error:.2f}. Right fraction [{lower:.3f}, {upper:.3f}].")
        print(f"  Compatible interaction [{deviation_lower:.3f}, {deviation_upper:.3f}].")

    cases = check_finite_allocations(8)
    print(f"Sharp endpoint formulas match all {cases} finite label-and-error configurations.")


if __name__ == "__main__":
    main()
