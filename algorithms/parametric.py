"""Finite monotone cuts for the exact robust Lipschitz prediction set."""
from bisect import bisect_left
from collections import deque
from itertools import accumulate


def minimum_source(rows, columns, edges, row_stop, column_start, state, matching):
    """Smallest source side on the free vertices of one contracted network."""
    row_index = {v: i for i, v in enumerate(rows)}
    col_index = {v: i for i, v in enumerate(columns)}
    out = [[] for _ in rows]
    for u, v in edges:
        out[row_index[u]].append(col_index[v])
    rows_on = [state <= row_stop[u] for u in rows]
    cols_on = [column_start[v] <= state for v in columns]
    _, left, right = matching(out, rows_on, cols_on)
    # Closure arcs have excess capacity even on matched edges. A disabled
    # column reached by a closure arc belongs to the cut's source side, too.
    left_seen = {i for i, enabled in enumerate(rows_on) if enabled and left[i] < 0}
    right_seen = set()
    pending = deque(left_seen)
    while pending:
        i = pending.popleft()
        for j in out[i]:
            if j in right_seen:
                continue
            right_seen.add(j)
            owner = right[j]
            if owner >= 0 and owner not in left_seen:
                left_seen.add(owner)
                pending.append(owner)
    return {rows[i] for i in left_seen}, {columns[j] for j in right_seen}


def switch_indices(row_stop, column_start, edges, states, stats, matching):
    """For each copy return the last state where it is in the smallest source side."""
    last_row = {}
    last_col = {}

    def visit(lo, hi, rows, columns, arcs, depth):
        if not rows and not columns:
            return
        if hi == lo + 1:
            last_row.update((u, lo) for u in rows)
            last_col.update((v, lo) for v in columns)
            return
        if not arcs:
            # A free row on its own stays on the source side while its
            # terminal arc is positive. A tied isolated column goes to the sink.
            last_row.update((u, min(hi - 1, max(lo, row_stop[u]))) for u in rows)
            last_col.update((v, lo) for v in columns)
            return
        mid = (lo + hi) // 2
        stats.cut_calls += 1
        stats.cut_depth = max(stats.cut_depth, depth)
        stats.cut_edge_volume += len(arcs)
        src_rows, src_cols = minimum_source(
            rows, columns, arcs, row_stop, column_start, mid, matching
        )
        # Earlier and later children have disjoint free vertices. Closure forbids
        # an arc going from a source row to a sink column at this midpoint.
        earlier, later = [], []
        for u, v in arcs:
            if u in src_rows:
                assert v in src_cols
                later.append((u, v))
            elif v not in src_cols:
                earlier.append((u, v))
        visit(lo, mid, [u for u in rows if u not in src_rows],
              [v for v in columns if v not in src_cols], earlier, depth + 1)
        visit(mid, hi, list(src_rows), list(src_cols), later, depth + 1)

    rows = sorted({u for u, _ in edges})
    columns = sorted({v for _, v in edges})
    visit(-1, states, rows, columns, edges, 1)
    return last_row, last_col


def solve_cells(lower, upper, residual, edges, lo, hi, budget, stats, matching, method):
    # A maximal matching covers every split edge by one of its endpoints.
    # It either rejects this instance or bounds every static oracle rank by 2k.
    used_rows, used_cols = set(), set()
    for u, v in edges:
        if u not in used_rows and v not in used_cols:
            used_rows.add(u)
            used_cols.add(v)
            if len(used_rows) > budget:
                return []
    stats.core_vertices = len({i for pair in edges for i in pair})
    coords = {lo, hi}
    for i in residual:
        if lo < lower[i] <= hi:
            coords.add(lower[i])
        if lo <= upper[i] < hi:
            coords.add(upper[i])
    points = sorted(coords)
    states = 2 * len(points) - 1
    stats.cells = states
    start, stop = {}, {}
    changes = [0] * (states + 1)

    def add(a, b, value):
        if a <= b:
            changes[a] += value
            changes[b + 1] -= value

    for i in residual:
        start[i] = states if lower[i] > hi else 2 * bisect_left(points, max(lo, lower[i]))
        stop[i] = -1 if upper[i] < lo else 2 * bisect_left(points, min(hi, upper[i]))
        add(start[i], stop[i], -1)
        stats.changes += int(lo < lower[i] <= hi) + int(lo <= upper[i] < hi)
    if method == "parametric":
        last_row, last_col = switch_indices(stop, start, edges, states, stats, matching)
        for i, last in last_row.items():
            add(last + 1, stop[i], 1)
        for i, last in last_col.items():
            add(start[i], last, 1)
    else:
        from .weighted import lifetime_matching

        selected = lifetime_matching(edges, stop, start, backend=method)
        stats.fresh_matchings = int(any(stop[u] >= start[v] for u, v in edges))
        for u, v in selected:
            add(start[v], stop[u], 1)

    # State 2j is a closed point. State 2j+1 is its right-hand open cell.
    # The closure of each feasible cell is feasible with the same witnesses.
    result = []
    for state, change in enumerate(accumulate(changes[:-1])):
        if len(residual) + change > budget:
            continue
        a, b = points[state // 2], points[(state + 1) // 2]
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], b)
        else:
            result.append((a, b))
    return result
