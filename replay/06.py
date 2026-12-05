"""Reproduce the exact and imperfect boundary-replay examples for paper 06."""

from itertools import product
from math import isclose
from random import Random


def advance(matrix, state):
    return tuple(sum(coefficient * value for coefficient, value in zip(row, state))
                 for row in matrix)


def responses(matrix, observed_size, lags):
    result = {}
    for source in range(observed_size):
        state = tuple(float(source == index) for index in range(len(matrix)))
        for lag in range(1, max(lags) + 1):
            state = advance(matrix, state)
            if lag in lags:
                for target in range(observed_size):
                    if source != target:
                        result[source, target, lag] = state[target]
    return result


def partition_strength(weights):
    size = len(weights)
    return min(
        min(max(weights[i][j] for i in range(size) for j in range(size)
                if mask & (1 << i) and not mask & (1 << j)),
            max(weights[j][i] for i in range(size) for j in range(size)
                if mask & (1 << i) and not mask & (1 << j)))
        for mask in range(1, (1 << size) - 1)
    )


def strongly_connected(weights, threshold):
    size = len(weights)
    for transpose in (False, True):
        reached = {0}
        pending = [0]
        while pending:
            source = pending.pop()
            for target in range(size):
                weight = weights[target][source] if transpose else weights[source][target]
                if threshold < weight and target not in reached:
                    reached.add(target)
                    pending.append(target)
        if len(reached) != size:
            return False
    return True


def verify_graphs(size):
    edges = [(i, j) for i in range(size) for j in range(size) if i != j]
    count = 0
    for values in product((0.0, 1.0), repeat=len(edges)):
        weights = [[0.0] * size for _ in range(size)]
        for (i, j), value in zip(edges, values):
            weights[i][j] = value
        assert (partition_strength(weights) > 0.5) == strongly_connected(weights, 0.5)
        count += 1
    return count


def boundary_only_interval(intact, replay, residual, disturbance):
    """Outer limits of d when residual attenuation and additive drift are bounded."""
    candidates = [
        (replay - attenuation * intact - change) / (1 - attenuation)
        for attenuation, change in product(residual, disturbance)
    ]
    return min(candidates), max(candidates)


def check_interval(intact, replay, residual, disturbance, expected):
    bounds = boundary_only_interval(intact, replay, residual, disturbance)
    assert all(isclose(value, target, abs_tol=1e-12) for value, target in zip(bounds, expected))
    for step_a, step_b in product(range(101), repeat=2):
        a = residual[0] + (residual[1] - residual[0]) * step_a / 100
        b = disturbance[0] + (disturbance[1] - disturbance[0]) * step_b / 100
        internal = (replay - a * intact - b) / (1 - a)
        assert bounds[0] - 1e-12 <= internal <= bounds[1] + 1e-12
    return bounds


def print_interval(label, bounds):
    print(f'{label}: [{bounds[0]:.4f}, {bounds[1]:.4f}]')


def main():
    internal = ((.2, .4), (.4, .2))
    external_relay = ((.2, 0, .4), (0, .2, .4), (.3, .3, 0))
    replay_cut = ((.2, 0, .4), (0, .2, .4), (0, 0, 0))
    lagged = responses(internal, 2, (1, 2))
    relay = responses(external_relay, 2, (1, 2))
    cut = responses(replay_cut, 2, (1, 2))
    for source, target in ((0, 1), (1, 0)):
        assert isclose(lagged[source, target, 1], .4)
        assert isclose(lagged[source, target, 2], .16)
        assert relay[source, target, 1] == 0
        assert isclose(relay[source, target, 2], .12)
        assert max(cut[source, target, 1], cut[source, target, 2]) == 0

    rng = Random(649)
    causal_state = recorded = (.5, -.5)
    for _ in range(100):
        increments = (rng.gauss(0, 1), rng.gauss(0, 1))
        causal_state = tuple(x + noise for x, noise in zip(advance(internal, causal_state), increments))
        recorded = tuple(x + noise for x, noise in zip(advance(internal, recorded), increments))
        assert causal_state == recorded
    print('Internal lagged response: 0.4000 at lag 1 and 0.1600 at lag 2 in either direction.')
    print('External relay: intact 0.1200 at lag 2, exact clamp 0.0000; lag 1 is zero in both.')
    print('Coupled unperturbed trajectory and prerecorded stream agree for all 100 generated states.')
    print(f'Partition criterion checked against reachability for {verify_graphs(4)} four-node graphs.')

    pure_relay = check_interval(.12, .024, (0, .20), (0, 0), (0, .024))
    weak_or_none = check_interval(.12, .06, (0, .5), (0, 0), (0, .06))
    bounded = check_interval(.12, .06, (0, .2), (-.01, .01), (.0325, .07))
    assert pure_relay[0] == 0
    assert weak_or_none[0] == 0
    assert bounded[0] > .03
    print_interval('Pure external relay at 20% residual transfer, response 0.0240', pure_relay)
    print_interval('Observed intact 0.1200, replay 0.0600, up to 50% residual transfer', weak_or_none)
    print_interval('Same observations, up to 20% residual transfer and 0.0100 change in both directions', bounded)
    print('At threshold 0.0300, the last case guarantees retained directed strength under the model.')
    print('Signed cancellation example: internal +0.1800, external −0.1800, intact 0.0000.')
    assert isclose(.18 + (-.18), 0)


if __name__ == '__main__':
    main()
