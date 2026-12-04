"""Exact partition cover by subset transforms on distinct matching constraints."""
from .fixed_partitions import WindowMatching, bits, partition_result


def subset_transform(values, inverse=False):
    """Subset sums (or their Möbius inverse), using exact Python integers."""
    result = list(values)
    stride = 1
    while stride < len(result):
        for block in range(0, len(result), 2 * stride):
            for lower in range(block, block + stride):
                upper = lower + stride
                if inverse:
                    result[upper] -= result[lower]
                else:
                    result[upper] += result[lower]
        stride *= 2
    return result


def minimum_partitions_ie(n, arcs, windows, *, backend="scipy"):
    """Return optimal chains and assignments; exponential in distinct nontrivial constraints."""
    model = WindowMatching(n, arcs, windows, backend)
    if not model.active:
        return partition_result(model, [0] if model.windows else [])
    # Dense masks index transforms; representative indices in the original list can have gaps.
    representatives = list(bits(model.active))
    size = 1 << len(representatives)
    def expand(mask):
        return sum(1 << representatives[i] for i in bits(mask))

    # Keep the exponential tables indexed only by dense t-bit masks.
    compatible = bytearray(size)
    compatible[0] = 1
    for mask in range(1, size):
        original = expand(mask)
        score, _ = model.witness(original)
        compatible[mask] = score == model.target(original)
    subset_counts = subset_transform(compatible)
    # N_0 is positive exactly on the empty set. Save only positivity for backtracking.
    possible = [bytearray(size)]
    possible[0][0] = 1
    powers = [1] * size
    for _ in representatives:
        powers = [old * count for old, count in zip(powers, subset_counts)]
        exact_unions = subset_transform(powers, inverse=True)
        possible.append(bytearray(value > 0 for value in exact_unions))
        if possible[-1][-1]:
            break
    remaining = size - 1
    groups = []
    for depth in range(len(possible) - 1, 0, -1):
        first = remaining & -remaining
        rest = remaining ^ first
        optional = rest
        while True:
            group = first | optional
            if compatible[group] and possible[depth - 1][remaining ^ group]:
                groups.append(expand(group))
                remaining ^= group
                break
            if not optional:
                raise RuntimeError("Cannot recover the certified cover.")
            optional = (optional - 1) & rest
    if remaining:
        raise RuntimeError("Recovered cover misses a constraint.")
    return partition_result(model, groups)
