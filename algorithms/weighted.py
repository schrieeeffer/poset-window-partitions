"""One maximum-weight partial matching is optimal at every threshold of the sweep."""


def lifetime_matching(edges, row_stop, column_start, *, backend="weighted"):
    """Return real (row, column) pairs, omitting edges with an empty lifetime.

    row_stop and column_start use inclusive, zero-based state ranks.
    'weighted' uses integer network simplex. 'assignment' uses sparse LAPJVsp.
    """
    arcs = [(u, v, row_stop[u] - column_start[v] + 1)
            for u, v in edges if row_stop[u] >= column_start[v]]
    if not arcs:
        return []
    rows = sorted({u for u, _, _ in arcs})
    cols = sorted({v for _, v, _ in arcs})
    if backend == "assignment":
        # LAPJVsp uses binary64. Use the integer backend for oversized weights.
        magnitude = (len(rows) + len(cols) + 2) * (max(w for _, _, w in arcs) + 1)
        if magnitude < 2**45:
            return _sparse_assignment(rows, cols, arcs)
    elif backend != "weighted":
        raise ValueError("Unknown matching backend.")
    return _integer_transshipment(rows, cols, arcs)


def _integer_transshipment(rows, cols, arcs):
    import networkx as nx

    # Positive node numbers represent columns. Rows and the hub have distinct IDs.
    row_id = {u: -i - 1 for i, u in enumerate(rows)}
    col_id = {v: j + 1 for j, v in enumerate(cols)}
    hub = 0
    graph = nx.DiGraph()
    graph.add_node(hub, demand=len(rows) - len(cols))
    for u in rows:
        graph.add_node(row_id[u], demand=-1)
        graph.add_edge(row_id[u], hub, weight=0)
    for v in cols:
        graph.add_node(col_id[v], demand=1)
        graph.add_edge(hub, col_id[v], weight=0)
    for u, v, w in arcs:
        graph.add_edge(row_id[u], col_id[v], weight=-w)
    _, flow = nx.network_simplex(graph)
    return [(u, v) for u, v, _ in arcs if flow[row_id[u]][col_id[v]]]


def _sparse_assignment(rows, cols, arcs):
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    row_id = {u: i for i, u in enumerate(rows)}
    col_id = {v: j for j, v in enumerate(cols)}
    # Every row may use its private dummy. Adding one to each chosen edge keeps
    # the objective ordering and avoids stored zero weights in the sparse API.
    r = [row_id[u] for u, _, _ in arcs] + list(range(len(rows)))
    c = [col_id[v] for _, v, _ in arcs] + [len(cols) + i for i in range(len(rows))]
    weights = [w + 1 for _, _, w in arcs] + [1] * len(rows)
    graph = coo_matrix((np.asarray(weights, dtype=np.int64), (r, c)),
                       shape=(len(rows), len(cols) + len(rows))).tocsr()
    ii, jj = min_weight_full_bipartite_matching(graph, maximize=True)
    return [(rows[i], cols[j]) for i, j in zip(ii, jj) if j < len(cols)]
