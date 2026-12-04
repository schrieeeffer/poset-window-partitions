"""Strictly nested window instances realizing weak hypergraph colorings."""
from itertools import combinations


def realize(h, edges):
    """Encode every hyperedge on zero-based window levels by an independent component."""
    if h < 0:
        raise ValueError("The number of levels must be nonnegative.")
    left = [[("left anchor", j)] for j in range(h)] + [[]]
    right = [[("right anchor", j)] for j in range(h)]
    arcs = []
    for t, edge in enumerate(edges):
        edge = list(edge)
        if len(edge) < 2 or len(set(edge)) != len(edge) or not all(0 <= j < h for j in edge):
            raise ValueError("A hyperedge needs at least two distinct levels.")
        shared = [("shared", t, a) for a in range(len(edge)-1)]
        left[0].extend(shared)
        for position, j in enumerate(edge):
            sink = ("sink", t, j)
            private = ("private", t, j)
            right[j].append(sink)
            left[j+1].append(private)
            arcs.append((private, sink))
            if position > 0:
                arcs.append((shared[position - 1], sink))
            if position < len(shared):
                arcs.append((shared[position], sink))
    return _order_levels(h, left, right, arcs)


def realize_triples_as_paths(h, edges):
    """Realize each forbidden triple by a nine-vertex alternating path."""
    left = [[("left anchor", j)] for j in range(h)] + [[]]
    right = [[("right anchor", j)] for j in range(h)] + [[]]
    arcs = []
    for component, triple in enumerate(edges):
        a, b, c = sorted(triple)
        if not 0 <= a < b < c < h:
            raise ValueError("A triple needs three distinct levels in range.")
        levels = (c + 1, b + 1, b, a, c, a, a, a + 1, c + 1)
        nodes = [(component, i) for i in range(9)]
        for i, level in enumerate(levels):
            side = left if i % 2 == 0 else right
            side[level].append(nodes[i])
        for i in range(8):
            even = i if i % 2 == 0 else i + 1
            odd = 2 * i + 1 - even
            arcs.append((nodes[even], nodes[odd]))
    return _order_levels(h, left, right, arcs)


def _order_levels(h, left, right, arcs):
    vertices = [v for bucket in reversed(left) for v in bucket]
    first = len(vertices)
    vertices.extend(v for bucket in right for v in bucket)
    rank = {v:i for i,v in enumerate(vertices)}
    windows = []
    last = first-1
    for j in range(h):
        first -= len(left[j])
        last += len(right[j])
        windows.append((first,last))
    return len(vertices), [(rank[u],rank[v]) for u,v in arcs], windows


FANO = [(0,1,2),(0,3,4),(0,5,6),(1,3,5),(1,4,6),(2,3,6),(2,4,5)]


def named_instances():
    return [("one-triple", 3, [(0,1,2)]),
            ("Fano-minus-line", 7, FANO[:-1]),
            ("Fano", 7, FANO),
            ("complete-triples-7", 7, list(combinations(range(7),3))),
            ("complete-triples-9", 9, list(combinations(range(9),3))),
            ("complete-pairs-6", 6, list(combinations(range(6),2)))]
