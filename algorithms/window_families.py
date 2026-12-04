"""One optimal chain labelling for families of contiguous windows in trace order."""
from itertools import accumulate
from operator import index

from .budgets import _chains
from .dag_windows import _activity
from .ranges import Problem


def _ordered_windows(n, windows):
    """Stable integer sorting by left, then right endpoint, in O(n + h)."""
    n = index(n)
    if n < 0:
        raise ValueError("Negative event count.")
    count = 0
    by_right = [[] for _ in range(n)]
    by_left = [[] for _ in range(n)]
    for left, right in windows:
        left, right = index(left), index(right)
        if not 0 <= left <= right < n:
            raise ValueError("Expected inclusive window endpoints in the trace.")
        if left < right:
            by_right[right].append((left, count))
        count += 1
    for right, entries in enumerate(by_right):
        for left, location in entries:
            group = by_left[left]
            if not group or group[-1][0] != right:
                group.append((right, []))
            group[-1][1].append(location)
    ordered, positions = [], []
    for left, ends in enumerate(by_left):
        for right, locations in ends:
            ordered.append((left, right))
            positions.append(locations)
    obstruction = next(((outer, inner) for outer, inner in zip(ordered, ordered[1:])
                        if outer[1] > inner[1]), None)
    return count, ordered, positions, obstruction


def family_obstruction(n, windows):
    """Return two windows witnessing failure of the universal guarantee, or None.

    A particular dependency graph may admit common labels even for such a pair.
    Singletons impose no restriction. The input list may include duplicates.
    """
    return _ordered_windows(n, windows)[-1]


def dag_window_family(n, windows, arcs, *, backend="ortools", forest_shortcut=True):
    """Return widths in input order and one partition as tuples of original event IDs.

    Event IDs form a topological order. Inclusive windows can be out of order.
    This constructor accepts families guaranteed to work for every such DAG.
    """
    count, ordered, positions, obstruction = _ordered_windows(n, windows)
    if obstruction is not None:
        raise ValueError(f"No universal guarantee for windows {obstruction}; "
                         "a particular order may still admit common labels.")
    entry, exit_ = 0, 0
    active, lower, upper = [], [], []
    rank = [-1] * n
    for event in range(n):
        while entry < len(ordered) and ordered[entry][1] < event:
            entry += 1
        while exit_ < len(ordered) and ordered[exit_][0] <= event:
            exit_ += 1
        if entry < exit_:
            rank[event] = len(active)
            active.append(event)
            lower.append(entry)
            upper.append(exit_ - 1)
    edges = []
    for before, after in arcs:
        before, after = index(before), index(after)
        if not 0 <= before < after < n:
            raise ValueError("Expected a forward dependency in the supplied order.")
        if rank[before] >= 0 and rank[after] >= 0:
            edges.append((rank[before], rank[after]))
    changes, pairs = _activity(lower, upper, len(ordered), edges, True, backend, forest_shortcut)
    problem = Problem(tuple(lower), tuple(upper), (), tuple(active))
    chains = [members for members, _ in _chains(problem, pairs)]
    chains.extend((event,) for event, position in enumerate(rank) if position < 0)
    widths = [1] * count
    for value, locations in zip(accumulate(changes[:-1]), positions):
        for location in locations:
            widths[location] = value
    return widths, chains
