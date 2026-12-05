"""Replay the analytical examples in the matched nutrient continuation paper."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import isclose, log2


HISTORIES = tuple(product((-1, 1), repeat=2))
SEQUENCES = {-1: "RDRGR", 1: "RGRDR"}
DELTA = Fraction(3, 10)


def check_exposure_matching():
    delivered = [SEQUENCES[x] + SEQUENCES[y] for x, y in HISTORIES]
    counts = [Counter(sequence) for sequence in delivered]
    transitions = [Counter(zip(sequence, sequence[1:])) for sequence in delivered]
    assert all(count == counts[0] for count in counts)
    assert all(item == transitions[0] for item in transitions)


def outcome(sugar, state):
    if sugar == "G":
        return Fraction(40 + 8 * state, 100)
    return Fraction(50 - 4 * state, 100)


def check_constructive_models():
    for x, y in HISTORIES:
        for sugar in ("G", "D"):
            compressed = x * y
            first_record, last_record = x, y
            assert outcome(sugar, compressed) == outcome(sugar, first_record * last_record)

    first_pair = ((1, 1), (-1, -1))
    for z in (-1, 1):
        compressed = [outcome("G", x * y * z) for x, y in first_pair]
        retained = [outcome("G", x * z) for x, _ in first_pair]
        assert compressed[0] == compressed[1]
        assert retained[0] - retained[1] == Fraction(16, 100) * z

    predictive_profiles = {(outcome("G", x * y), outcome("G", x)) for x, y in HISTORIES}
    assert len(predictive_profiles) == 4

    # These monotone context maps act on crossing initial reserve distributions.
    for mapping, expected in ((lambda m: max(0, m - 1), Fraction(1, 2)),
                              (lambda m: min(m, 1), Fraction(-1, 2))):
        positive_order_mean = Fraction(mapping(0) + mapping(2), 2)
        negative_order_mean = mapping(1)
        assert positive_order_mean - negative_order_mean == expected


def check_distribution_bound():
    # For binary categories and a normalized outcome, every extreme readout
    # has values in {0,1}. Enumeration yields the sharp bound.
    measured_p = (Fraction(52, 100), Fraction(48, 100))
    measured_q = (Fraction(48, 100), Fraction(52, 100))
    true_p = (Fraction(54, 100), Fraction(46, 100))
    true_q = (Fraction(46, 100), Fraction(54, 100))

    def total_variation(left, right):
        return sum(abs(a - b) for a, b in zip(left, right)) / 2

    corrected = total_variation(measured_p, measured_q) + total_variation(measured_p, true_p) + total_variation(measured_q, true_q)
    contrasts = [abs(sum(value * (a - b) for value, a, b in zip(readout, true_p, true_q)))
                 for readout in product((0, 1), repeat=2)]
    assert total_variation(measured_p, measured_q) == Fraction(4, 100)
    assert max(contrasts) == corrected == Fraction(8, 100)


def check_growth_payoff():
    def probability(sugar, schedule, x, y):
        galactose = Fraction(1, 2) + schedule * DELTA * x * y
        return galactose if sugar == "G" else 1 - galactose

    for schedule, x in product((-1, 1), repeat=2):
        assert sum(probability("G", schedule, x, y) for y in (-1, 1)) / 2 == Fraction(1, 2)
    for schedule, y in product((-1, 1), repeat=2):
        assert sum(probability("G", schedule, x, y) for x in (-1, 1)) / 2 == Fraction(1, 2)

    def payoff(schedule):
        return sum(probability(s, schedule, x, y) * outcome(s, x * y) / 4
                   for x, y in HISTORIES for s in ("G", "D"))

    interaction = sum(x * y * (outcome("G", x * y) - outcome("D", x * y))
                      for x, y in HISTORIES) / 4
    assert payoff(1) == Fraction(486, 1000)
    assert payoff(-1) == Fraction(414, 1000)
    assert payoff(0) == Fraction(450, 1000)
    assert payoff(1) - payoff(-1) == 2 * DELTA * interaction == Fraction(72, 1000)

    information = 0.0
    for x, y in HISTORIES:
        for sugar in ("G", "D"):
            conditional = float(probability(sugar, 1, x, y))
            information += conditional * log2(2 * conditional) / 4
    assert isclose(information, 1 + 0.8 * log2(0.8) + 0.2 * log2(0.2))


if __name__ == "__main__":
    check_exposure_matching()
    check_constructive_models()
    check_distribution_bound()
    check_growth_payoff()
    print("03 verified equal transition counts, equivalent immediate models, four predictive classes,")
    print("a sharp 0.08 measurement bound and standardized growth values of 0.486 and 0.414.")
