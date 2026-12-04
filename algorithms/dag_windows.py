"""Simultaneous widths and event chains from a topologically ordered dependency DAG."""
from collections import deque
from graphlib import TopologicalSorter
from itertools import accumulate
from math import inf
from numbers import Integral
from operator import index as integer_index

from .budgets import _answers_from_changes, _chains, _ranks
from .ranges import Problem


class _TokenLists:
    """Concatenate and split sequences of source IDs using implicit splay trees.

    Node i+1 represents event i. Zero denotes an empty tree. Each operation
    takes amortized logarithmic time, regardless of the lengths of routed paths.
    """
    def __init__(self, n):
        self.left = [0] * (n+1)
        self.right = [0] * (n+1)
        self.parent = [0] * (n+1)
        self.size = [0] + [1] * n

    def _update(self, v):
        self.size[v] = 1 + self.size[self.left[v]] + self.size[self.right[v]]

    def _rotate(self, v):
        p = self.parent[v]
        g = self.parent[p]
        if self.left[p] == v:
            middle = self.right[v]
            self.left[p], self.right[v] = middle, p
        else:
            middle = self.left[v]
            self.right[p], self.left[v] = middle, p
        if middle:
            self.parent[middle] = p
        self.parent[p], self.parent[v] = v, g
        if g:
            if self.left[g] == p:
                self.left[g] = v
            else:
                self.right[g] = v
        self._update(p)
        self._update(v)

    def _splay(self, v):
        while self.parent[v]:
            p = self.parent[v]
            g = self.parent[p]
            if g:
                same = (self.left[g] == p) == (self.left[p] == v)
                self._rotate(p if same else v)
            self._rotate(v)
        return v

    def join(self, a, b):
        if not a or not b:
            return a or b
        while self.right[a]:
            a = self.right[a]
        self._splay(a)
        self.right[a], self.parent[b] = b, a
        self._update(a)
        return a

    def split(self, root, k):
        if k == 0:
            return 0, root
        if k == self.size[root]:
            return root, 0
        if not 0 < k < self.size[root]:
            raise ArithmeticError("Flow requests more tokens than are present.")
        v = root
        while k != self.size[self.left[v]] + 1:
            left_size = self.size[self.left[v]]
            if k <= left_size:
                v = self.left[v]
            else:
                k -= left_size + 1
                v = self.right[v]
        self._splay(v)
        rest = self.right[v]
        self.right[v], self.parent[rest] = 0, 0
        self._update(v)
        return v, rest


def _mincost(tails, heads, caps, costs, backend):
    if backend == "networkx":
        import networkx as nx
        graph = nx.DiGraph()
        for u, v, cap, cost in zip(tails, heads, caps, costs):
            graph.add_edge(u, v, capacity=cap, weight=cost)
        _, flow = nx.network_simplex(graph)
        return [flow[u][v] for u, v in zip(tails, heads)]
    from ortools.graph.python import min_cost_flow
    import numpy as np
    flow = min_cost_flow.SimpleMinCostFlow()
    indices = flow.add_arcs_with_capacity_and_unit_cost(np.asarray(tails,dtype=np.int32),
                np.asarray(heads,dtype=np.int32), np.asarray(caps,dtype=np.int64),
                np.asarray(costs,dtype=np.int64))
    status = flow.solve()
    if status != flow.OPTIMAL:
        raise ArithmeticError(f"OR-Tools circulation returned {status}.")
    return flow.flows(indices).tolist()


def _forest_matching(out, edges, lower, upper):
    if all(len(row) <= 1 for row in out):
        # An in-forest: choose the last parent to leave each child.
        last = {}
        for i,j in edges:
            if j not in last or upper[i] > upper[last[j]]:
                last[j] = i
        return [(i,j) for j,i in last.items()]
    indegree = [0]*len(out)
    for _,j in edges:
        indegree[j] += 1
        if indegree[j] > 1:
            return None
    # An out-forest: choose the first child to enter each parent.
    return [(i,min(row,key=lower.__getitem__)) for i,row in enumerate(out) if row]


def _activity(lower, upper, states, arcs, certificate, backend, forest_shortcut):
    n = len(lower)
    if backend not in ("ortools", "networkx"):
        raise ValueError("Expected ortools or networkx.")
    raw = [[] for _ in range(n)]
    for u, v in arcs:
        try:
            u, v = integer_index(u), integer_index(v)
        except TypeError as exc:
            raise ValueError("Dependency endpoints must be integers.") from exc
        if not 0 <= u < v < n:
            raise ValueError("Each dependency must go forward in the supplied order.")
        if lower[u] > lower[v] or upper[u] > upper[v]:
            raise ValueError("Both activity endpoints must be nondecreasing along each arc.")
        if lower[v] <= upper[u]:
            raw[u].append(v)
    seen = [-1]*n
    out = [[] for _ in range(n)]
    edges = []
    for i,row in enumerate(raw):
        for j in row:
            if seen[j] != i:
                seen[j] = i
                out[i].append(j)
                edges.append((i,j))
    shortcut = _forest_matching(out,edges,lower,upper) if forest_shortcut else None
    starts, stops = [0]*n, [0]*n
    if shortcut is not None:
        for i,j in shortcut:
            starts[i],stops[j] = 1,1
    elif edges:
        # Arrival vertex 2*i precedes departure 2*i+1. A chosen source token
        # starts at departure, so it can only end at a strictly later event.
        source, sink = 2*n, 2*n+1
        tails, heads, caps, costs = [], [], [], []
        def arc(u, v, cap, cost):
            tails.append(u)
            heads.append(v)
            caps.append(cap)
            costs.append(cost)
        # The sum of transit costs telescopes to lower[j] - lower[i].
        incoming = {j for _,j in edges}
        source_arcs, sink_arcs = [], []
        for i in range(n):
            if out[i]:
                source_arcs.append((i,len(tails)))
                arc(source, 2*i+1, 1, lower[i]-upper[i]-1)
            if i in incoming:
                sink_arcs.append((i,len(tails)))
                arc(2*i, sink, 1, 0)
                if out[i]:
                    arc(2*i, 2*i+1, n, 0)
        first_transit = len(tails)
        for i, j in edges:
            arc(2*i+1, 2*j, n, lower[j]-lower[i])
        arc(sink, source, n, 0)
        flows = _mincost(tails, heads, caps, costs, backend)
        for i, idx in source_arcs:
            starts[i] = flows[idx]
        for i, idx in sink_arcs:
            stops[i] = flows[idx]
    changes = [0]*(states+1)
    for i in range(n):
        changes[lower[i]] += 1-stops[i]
        changes[upper[i]+1] -= 1-starts[i]
    if not certificate:
        return changes, []
    if shortcut is not None:
        return changes, shortcut

    pairs = []
    if edges:
        shipments = [[] for _ in range(n)]
        for (i,j), amount in zip(edges, flows[first_transit:-1]):
            if amount:
                shipments[i].append((j,amount))
        lists = _TokenLists(n)
        arrivals = [0]*n
        for j in range(n):
            root = arrivals[j]
            if stops[j]:
                token, root = lists.split(root, 1)
                i = token-1
                if i < 0 or upper[i]+1 < lower[j]:
                    raise ArithmeticError("An optimal flow cannot contain a negative-profit pair.")
                if upper[i] >= lower[j]:
                    pairs.append((i,j))
            if starts[j]:
                root = lists.join(root, j+1)
            for dest, amount in shipments[j]:
                batch, root = lists.split(root, amount)
                arrivals[dest] = lists.join(arrivals[dest], batch)
            if root:
                raise ArithmeticError("Unrouted tokens at an event.")
    return changes, pairs


def dag_windows(n, w, arcs, *, certificate=False, backend="ortools", forest_shortcut=True):
    """List all fixed-length widths in a topologically ordered dependency DAG.

    With certificate=True also return (chain members, active window-start range)
    for each chain. Event IDs are 0..n-1. Redundant dependencies are accepted.
    """
    if not isinstance(n, Integral) or not isinstance(w, Integral) or not 1 <= w <= n:
        raise ValueError("Expected 1 <= w <= n and integer event counts.")
    lower = [max(0, i-w+1) for i in range(n)]
    upper = [min(i, n-w) for i in range(n)]
    changes, pairs = _activity(lower,upper,n-w+1,arcs,certificate,backend,forest_shortcut)
    widths = list(accumulate(changes[:-1]))
    if certificate:
        return widths, _chains(Problem(tuple(lower),tuple(upper),(),tuple(range(n))),pairs)
    return widths


def dag_ranges(intervals, arcs, *, certificate=False, backend="ortools", forest_shortcut=True):
    """All exact budget ranges from closed projections and a generating conflict DAG.

    The caller supplies a DAG whose reachability equals the conflict order.
    Intervals may have tied endpoints. The topological order is computed here.
    Returned chains use the caller's original observation IDs.
    """
    values = list(intervals)
    n = len(values)
    if any(not -inf < a <= b < inf for a,b in values):
        raise ValueError("Expected nonempty closed intervals with finite endpoints.")
    order = TopologicalSorter()
    for i in range(n):
        order.add(i)
    edges = list(arcs)
    for i,j in edges:
        if not isinstance(i, Integral) or not isinstance(j, Integral) or not 0 <= i < n or not 0 <= j < n:
            raise ValueError("Dependency endpoint outside the observation list.")
        order.add(j,i)
    ids = tuple(order.static_order())
    if not n:
        return ([[(-inf,inf)]],[]) if certificate else [[(-inf,inf)]]
    rank = {i:k for k,i in enumerate(ids)}
    problem = Problem(tuple(values[i][0] for i in ids),tuple(values[i][1] for i in ids),(),ids)
    coords,lower,upper = _ranks(problem)
    changes,pairs = _activity(lower,upper,2*len(coords)-1,
                              ((rank[i],rank[j]) for i,j in edges),certificate,backend,forest_shortcut)
    answers = _answers_from_changes(coords,n,changes)
    return (answers,_chains(problem,pairs)) if certificate else answers


def window_antichain(n, w, arcs, chains, start):
    """Recover one largest set of concurrent events from a dag_windows certificate.

    This single-window query scans the input edges and chains once. The chains
    must be a simultaneous minimum partition for this DAG and this window length.
    """
    if not 1 <= w <= n or not 0 <= start <= n-w:
        raise ValueError("Invalid window length or start.")
    stop = start+w
    out = [[] for _ in range(w)]
    for i,j in arcs:
        if start <= i < j < stop:
            out[i-start].append(j-start)
    following, previous = [-1]*w, [-1]*w
    touched = 0
    for members,_ in chains:
        last = -1
        for event in members:
            if start <= event < stop:
                v = event-start
                if last < 0:
                    touched += 1
                else:
                    following[last], previous[v] = v, last
                last = v
    left = [mate < 0 for mate in following]
    right, scanned = [False]*w, [False]*w
    queue = deque(i for i,val in enumerate(left) if val)
    while queue:
        i = queue.popleft()
        if scanned[i]:
            continue
        scanned[i] = True
        for j in out[i]:
            if right[j]:
                continue
            right[j] = True
            queue.append(j)  # Relay strict reachability through this event.
            mate = previous[j]
            if mate >= 0 and not left[mate]:
                left[mate] = True
                queue.append(mate)
    antichain = [start+i for i in range(w) if left[i] and not right[i]]
    if len(antichain) != touched:
        raise ValueError("The supplied chains do not certify this window.")
    return antichain
