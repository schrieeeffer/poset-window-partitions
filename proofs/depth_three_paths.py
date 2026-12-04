"""A depth-three laminar window instance for a nonempty formula with three distinct variables per clause."""
from itertools import combinations


def encode(clauses):
    clauses = [tuple(c) for c in clauses]
    if not clauses or any(len(c) != 3 or 0 in c or len({abs(v) for v in c}) != 3 for c in clauses):
        raise ValueError("Expected nonempty 3-CNF with three different variables in every clause.")
    # A clause has a header, two leaf windows and a footer. The first literal uses the header's parent window.
    top = []
    bottom = []
    blocks = [[[], [], [], []] for c in clauses]
    arcs = []
    graph_count = 0

    def path(center, first, second, left_end, right_end):
        nonlocal graph_count
        nodes = [(graph_count, i) for i in range(7)]
        graph_count += 1
        center.append(nodes[3])
        first.extend((nodes[1], nodes[2]))
        second.extend((nodes[5], nodes[4]))
        left_end.append(nodes[0])
        right_end.append(nodes[6])
        arcs.extend((nodes[i], nodes[i + delta]) for i in (1, 3, 5) for delta in (-1, 1))

    for head, left_leaf, right_leaf, tail in blocks:
        path(head, left_leaf, right_leaf, tail, tail)
    occurrences = [(j, k, v) for j, clause in enumerate(clauses) for k, v in enumerate(clause)]
    for (j, k, v), (other, pos, value) in combinations(occurrences, 2):
        if value == -v:
            path(top, blocks[j][k], blocks[other][pos],
                 blocks[j][3] if k else bottom, blocks[other][3] if pos else bottom)
    events = ["root begin", *top]
    windows = []
    for head, left_leaf, right_leaf, tail in blocks:
        left = len(events)
        events.extend(head)
        for leaf in (left_leaf, right_leaf):
            first = len(events)
            events.extend(leaf)
            windows.append((first, len(events) - 1))
        events.extend(tail)
        windows.append((left, len(events) - 1))
    events.extend([*bottom, "root end"])
    windows.append((0, len(events) - 1))
    index = {v: i for i, v in enumerate(events)}
    edges = [(index[x], index[y]) for x, y in arcs]
    assert len(index) == len(events) and all(u < v for u, v in edges)
    return len(events), edges, windows
