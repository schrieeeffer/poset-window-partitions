"""Exact matching enumeration for nested windows of widths d, d-1, ..., 1."""
from collections import deque


def fixed_width_counts(depth, added):
    """Enumerate matching profiles and return an exact minimum cover for the nested construction."""
    # In a height-two order every chain is either a singleton or one matched pair.
    edges = [{i+1} if i < depth-1 else set(range(depth)) for i in range(depth)]
    for i in range(added):
        edges[i].add(i)
    profiles = set()
    partitions = 0

    def enumerate_pairs(i, used, profile):
        nonlocal partitions
        if i == depth:
            partitions += 1
            profiles.add(profile)
            return
        enumerate_pairs(i+1, used, profile)
        for col in sorted(edges[i]-used):
            # A link enters exactly those windows whose two endpoints contain it.
            inner = min(i,col)
            updated = tuple(score+int(j <= inner) for j,score in enumerate(profile))
            enumerate_pairs(i+1,used | {col},updated)

    enumerate_pairs(0, set(), (0,)*depth)
    maxima = [max(q[j] for q in profiles) for j in range(depth)]
    widths = [2*(depth-j)-v for j,v in enumerate(maxima)]
    served = {sum(1 << j for j in range(depth) if q[j] == maxima[j]) for q in profiles}
    full = (1 << depth)-1
    queue = deque([(0,0)])
    visited = {0}
    while queue:
        mask, cost = queue.popleft()
        if mask == full:
            return dict(depth=depth, added=added, widths=widths, minimum=cost, partitions_examined=partitions)
        for extra in served:
            joint = mask | extra
            if joint not in visited:
                visited.add(joint)
                queue.append((joint,cost+1))
    raise AssertionError("Every window has at least one optimal partition.")
