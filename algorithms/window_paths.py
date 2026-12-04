"""Two-partition decision on inclusion-ordered windows of a height-two path forest."""
from itertools import combinations
from .fixed_partitions import WindowMatching, bits, partition_result


def weak_two_coloring(num_vertices, forbidden):
    """Two colors for constraints of size two or three, by first-true-literal branching."""
    clauses = []
    for edge in forbidden:
        positive = tuple(i + 1 for i in edge)
        clauses.extend((positive, tuple(-v for v in positive)))
    stack = [{}]
    while stack:
        chosen = stack.pop()
        pending = None
        for clause in clauses:
            if any(chosen.get(abs(lit)) == (lit > 0) for lit in clause if abs(lit) in chosen):
                continue
            free = [lit for lit in clause if abs(lit) not in chosen]
            if pending is None or len(free) < len(pending):
                pending = free
            if not free:
                break
        if pending is None:
            return [chosen.get(i + 1, False) for i in range(num_vertices)]
        prefix = chosen.copy()
        for lit in pending:
            var = abs(lit)
            branch = prefix.copy()
            branch[var] = lit > 0
            stack.append(branch)
            prefix[var] = lit < 0
    return None


def two_partitions_on_nested_paths(n, arcs, windows, *, backend="scipy"):
    """Return the minimum if at most two partitions suffice, or None otherwise."""
    arcs = list(dict.fromkeys(tuple(pair) for pair in arcs))
    model = WindowMatching(n, arcs, windows, backend)
    nested = sorted(model.windows, key=lambda w: (w[0], -w[1]))
    if any(b < d for (_, b), (_, d) in zip(nested, nested[1:])):
        raise ValueError("Windows must be totally ordered by inclusion.")
    if {u for u, _ in arcs} & {v for _, v in arcs}:
        raise ValueError("The order must have height at most two.")
    neighbors = [set() for _ in range(n)]
    for u, v in arcs:
        neighbors[u].add(v)
        neighbors[v].add(u)
    if any(len(row) > 2 for row in neighbors):
        raise ValueError("Every dependency component must be a path or singleton.")
    seen = set()
    stack = [i for i, row in enumerate(neighbors) if len(row) <= 1]
    while stack:
        v = stack.pop()
        if v not in seen:
            seen.add(v)
            stack.extend(neighbors[v] - seen)
    if len(seen) != n:
        raise ValueError("The dependency graph contains a cycle.")
    if model.feasible(model.active):
        return partition_result(model, [model.active] if nested else [])
    reps = list(bits(model.active))
    cores = []
    bad_pairs = set()
    for size in (2, 3):
        for indices in combinations(range(len(reps)), size):
            if size == 3 and any(p in bad_pairs for p in combinations(indices, 2)):
                continue
            mask = sum(1 << reps[i] for i in indices)
            if not model.feasible(mask):
                cores.append(indices)
                if size == 2:
                    bad_pairs.add(indices)
    labels = weak_two_coloring(len(reps), cores)
    if labels is None:
        return None
    classes = [0, 0]
    for idx, color in zip(reps, labels):
        classes[int(color)] |= 1 << idx
    return partition_result(model, [mask for mask in classes if mask])
