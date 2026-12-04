"""Full corruption-budget path for a finite metric, including singleton predictions."""
from itertools import accumulate
from math import inf

from .parametric import switch_indices
from .ranges import Stats, _hk_pairs
from .weighted import lifetime_matching


def _ranks(problem):
    coordinates = sorted(set(problem.lower) | set(problem.upper))
    point_state = {x: 2 * j for j, x in enumerate(coordinates)}
    start = [point_state[x] for x in problem.lower]
    stop = [point_state[x] for x in problem.upper]
    return coordinates, start, stop


def _chains(problem, selected):
    successor = dict(selected)
    nonroots = {j for _, j in selected}
    chains = []
    for i in range(len(problem.lower)):
        if i in nonroots:
            continue
        members = [problem.original[i]]
        tail = i
        while tail in successor:
            tail = successor[tail]
            members.append(problem.original[tail])
        chains.append((tuple(members), (problem.lower[i], problem.upper[tail])))
    return chains


def _matching_from_cuts(edges, start, stop, states):
    """Recover a simultaneous matching from the dual cover counts of the nested cuts."""
    if not any(stop[i] >= start[j] for i, j in edges):
        return []
    last_row, last_col = switch_indices(stop, start, edges, states, Stats(), _hk_pairs)
    n = len(start)
    row_price = [max(0, end - last_row.get(i, end)) for i, end in enumerate(stop)]
    col_price = [max(0, last_col.get(j, -1) - begin + 1) for j, begin in enumerate(start)]
    # Only edges tight for the matching dual can appear in an optimal matching.
    adjacent = [[] for _ in range(n)]
    for i, j in edges:
        lifetime = stop[i] - start[j] + 1
        if lifetime > 0 and lifetime == row_price[i] + col_price[j]:
            adjacent[i].append(j)
    # An unmatched real vertex must have zero price. Its private dummy can
    # cover it; arbitrary dummy--dummy pairs complete a partial matching.
    dummy_columns = list(range(n, 2 * n))
    for i, price in enumerate(row_price):
        if price == 0:
            adjacent[i].append(n + i)
    for j, price in enumerate(col_price):
        adjacent.append(([j] if price == 0 else []) + dummy_columns)
    enabled = [True] * (2 * n)
    size, mate, _ = _hk_pairs(adjacent, enabled, enabled)
    if size != 2 * n:
        raise RuntimeError("The nested-cut dual has no tight perfect completion.")
    return [(i, j) for i, j in enumerate(mate[:n]) if j < n]


def chain_envelopes(problem, backend="weighted"):
    """Return a simultaneous chain partition with original report IDs and closed envelopes."""
    if backend not in ("weighted", "assignment", "parametric"):
        raise ValueError("Expected weighted, assignment, or parametric.")
    coordinates, start, stop = _ranks(problem)
    if backend == "parametric":
        selected = _matching_from_cuts(problem.edges, start, stop, max(0, 2 * len(coordinates) - 1))
    else:
        selected = lifetime_matching(problem.edges, stop, start, backend=backend)
    return _chains(problem, selected)


def solve_all(problem, method="weighted"):
    """Return R_0, ..., R_n in one run. The last entry is always the whole line."""
    if method not in ("weighted", "assignment", "parametric"):
        raise ValueError("Expected weighted, assignment, or parametric.")
    n = len(problem.lower)
    if n == 0:
        return [[(-inf, inf)]]
    coordinates, start, stop = _ranks(problem)
    states = 2 * len(coordinates) - 1
    changes = [0] * (states + 1)

    def add(first, last, weight):
        if first <= last:
            changes[first] += weight
            changes[last + 1] -= weight

    if method == "parametric":
        last_row, last_column = switch_indices(
            stop, start, problem.edges, states, Stats(), _hk_pairs
        )
        for first, last in zip(start, stop):
            add(first, last, 1)
        for i, last in last_row.items():
            add(last + 1, stop[i], -1)
        for j, last in last_column.items():
            add(start[j], last, -1)
    else:
        selected = lifetime_matching(problem.edges, stop, start, backend=method)
        point_state = {x: 2 * j for j, x in enumerate(coordinates)}
        for _, (lower, upper) in _chains(problem, selected):
            add(point_state[lower], point_state[upper], 1)

    return _answers_from_changes(coordinates, n, changes)


def _answers_from_changes(coordinates, n, changes):
    """Decode jumps on alternating endpoint/gap states, including the final close."""
    answers = [[] for _ in range(n)] + [[(-inf, inf)]]
    # Crossing into a singleton can open several levels. Moving to its right
    # can close several, including exactly the same levels at an isolated point.
    opened = [None] * (n + 1)
    previous = 0
    for state, depth in enumerate(accumulate(changes)):
        x = coordinates[state // 2]
        if depth > previous:
            for level in range(previous + 1, depth + 1):
                opened[level] = x
        elif depth < previous:
            for level in range(depth + 1, previous + 1):
                answers[n - level].append((opened[level], x))
        previous = depth
    return answers
