"""Minimum worst-case number of chain partitions for contiguous windows."""
from bisect import bisect_left

from .window_families import _ordered_windows, dag_window_family


def window_layers(n, windows):
    """Return a zero-based layer per query and a longest strictly nested sequence.

    Singletons go in layer zero. An empty query list needs no partition. When
    all queries are singletons the sequence is empty and one layer suffices.
    Repeated windows receive the same layer. Endpoints are inclusive.
    """
    count, ordered, positions, _ = _ordered_windows(n, windows)
    layers = [0] * count
    tails, tail_indices, parents = [], [], []
    for k, (_, right) in enumerate(ordered):
        level = bisect_left(tails, -right)
        parents.append(tail_indices[level - 1] if level else -1)
        if level == len(tails):
            tails.append(-right)
            tail_indices.append(k)
        else:
            tails[level] = -right
            tail_indices[level] = k
        for position in positions[k]:
            layers[position] = level
    nested = []
    k = tail_indices[-1] if tail_indices else -1
    while k >= 0:
        nested.append(ordered[k])
        k = parents[k]
    return layers, nested[::-1]


def dag_window_layers(n, windows, arcs, *, backend="ortools", forest_shortcut=True):
    """Return widths, global chain partitions, and the partition used by each query.

    The number of partitions is worst-case optimal for these window endpoints.
    A particular DAG may have an optimum using fewer partitions.
    """
    windows = list(windows)
    assignments, _ = window_layers(n, windows)
    groups = [[] for _ in range(max(assignments, default=-1) + 1)]
    for position, level in enumerate(assignments):
        groups[level].append(position)
    arcs = list(arcs)
    widths = [0] * len(windows)
    partitions = []
    if not groups:
        dag_window_family(n, [], arcs, backend=backend, forest_shortcut=forest_shortcut)
    for positions in groups:
        queries = [windows[i] for i in positions]
        values, chains = dag_window_family(n, queries, arcs, backend=backend,
                                          forest_shortcut=forest_shortcut)
        for i, width in zip(positions, values, strict=True):
            widths[i] = width
        partitions.append(chains)
    return widths, partitions, assignments
