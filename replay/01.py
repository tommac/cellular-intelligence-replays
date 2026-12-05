"""Reproduce the schedule-balancing result and two model predictions for paper 01."""

from collections import Counter
from itertools import combinations, product
from math import exp, isclose, log2
from random import Random
from statistics import mean


BITS = (0, 1)
TRIPLES = tuple(product(BITS, repeat=3))
SWITCHABLE = tuple(row for row in TRIPLES if sum(row) % 2)
FIXED = tuple(row for row in TRIPLES for _ in range(1 + sum(row) % 2))


def transition_counts(sequence):
    return Counter(zip(sequence, sequence[1:]))


def build_tracks(rng):
    """Return two full tracks each for context, cue and outcome."""
    fixed = list(FIXED)
    rng.shuffle(fixed)
    training = [(row, False) for row in fixed[:8]]
    training.extend((row, True) for row in SWITCHABLE)
    rng.shuffle(training)
    training.extend((row, False) for row in fixed[8:])
    return tuple(
        tuple(tuple(row[dimension] ^ (choice * switch) for row, switch in training)
              for choice in BITS)
        for dimension in range(3)
    )


def arm_schedules(tracks, parity):
    return tuple(
        tuple(zip(*(pair[choice] for pair, choice in zip(tracks, choices))))
        for choices in TRIPLES if sum(choices) % 2 == parity
    )


def pair_streams(schedules, dimensions):
    i, j = dimensions
    return Counter(tuple((trial[i], trial[j]) for trial in schedule) for schedule in schedules)


def verify_family(tracks):
    predictive, yoked = (arm_schedules(tracks, parity) for parity in BITS)
    all_schedules = predictive + yoked
    assert len(set(all_schedules)) == 8
    assert len({schedule[-4:] for schedule in all_schedules}) == 1
    for parity, arm in enumerate((predictive, yoked)):
        for schedule in arm:
            expected = {row: (3 if sum(row) % 2 else 1) if parity == 0 else 2
                        for row in TRIPLES}
            assert Counter(schedule) == expected
            for i, j in combinations(range(3), 2):
                assert Counter((row[i], row[j]) for row in schedule) == {
                    pair: 4 for pair in product(BITS, repeat=2)
                }
    for dimensions in combinations(range(3), 2):
        assert pair_streams(predictive, dimensions) == pair_streams(yoked, dimensions)
    return predictive, yoked


def track_string(track):
    return ''.join(map(str, track))


def sigmoid(value):
    return 1 / (1 + exp(-value))


def history_register_predictions(parity):
    """Adversarial toy output using independently stored track identities."""
    def pooled_response(arm_parity):
        return mean(sigmoid(-3 + 2 * sum(row)) for row in TRIPLES if sum(row) % 2 == arm_parity)

    diagonal = .5 + (pooled_response(parity) - pooled_response(1)) / 2
    return diagonal, 1 - diagonal


def compound_estimator(schedules):
    return [mean(mean(outcome for context, cue, outcome in schedule if (context, cue) == pair)
                 for schedule in schedules) for pair in product(BITS, repeat=2)]


def main():
    rng = Random(649)
    families = []
    attempts = 0
    while len(families) < 64 and attempts < 50000:
        attempts += 1
        tracks = build_tracks(rng)
        # This optional restriction also matches the adjacent transitions of each stream.
        if tracks in families or any(transition_counts(left) != transition_counts(right)
                                     for left, right in tracks):
            continue
        verify_family(tracks)
        families.append(tracks)
    assert len(families) == 64
    predictive, yoked = verify_family(families[0])
    assert compound_estimator(predictive) == [.75, .25, .25, .75]
    assert compound_estimator(yoked) == [.5, .5, .5, .5]
    entropy_gain = 1 + .75 * log2(.75) + .25 * log2(.25)
    assert isclose(entropy_gain, .18872187554086717)

    even_high, even_low = history_register_predictions(0)
    odd_high, odd_low = history_register_predictions(1)
    register_contrast = (even_high - even_low) - (odd_high - odd_low)
    assert isclose(register_contrast, .12030080453, abs_tol=1e-9)

    print(f'Verified {len(families)} distinct eight-schedule families in {attempts} generated candidates.')
    print('Within every family: exact pairwise trial tables, exact full two-stream history multisets,')
    print('matched adjacent transitions for all three streams, and four common terminal trials.')
    for name, (left, right) in zip(('context', 'weak cue', 'strong tap'), families[0]):
        print(f'Example {name:10s} tracks: {track_string(left)}  {track_string(right)}')
    print(f'Compound outcome rates (00, 01, 10, 11): {compound_estimator(predictive)} vs {compound_estimator(yoked)}')
    print(f'Compound information gain over either component: {entropy_gain:.6f} bits per trial.')
    print(f'Independent registers, diagonal/off-diagonal: {even_high:.6f}/{even_low:.6f} (predictive) ' 
          f'and {odd_high:.6f}/{odd_low:.6f} (yoked).')
    print(f'Apparent crossover contrast from nonlinear pooling alone: {register_contrast:.6f}.')


if __name__ == '__main__':
    main()
