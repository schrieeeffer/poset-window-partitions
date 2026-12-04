"""Exact scalar Lipschitz prediction sets with interval labels and an outlier budget.

All computations are additions, multiplications and comparisons on input numbers.
Pass Python integers or fractions.Fraction for exact ties. The distance matrix and
distances to the query must form one metric; full triangle validation is optional.
"""
from collections import deque
from dataclasses import dataclass
from math import inf
from numbers import Integral


@dataclass(frozen=True)
class Problem:
    lower: tuple
    upper: tuple
    edges: tuple
    original: tuple


@dataclass
class Stats:
    edges: int = 0
    forced: int = 0
    core_edges: int = 0
    core_vertices: int = 0
    cells: int = 0
    changes: int = 0
    path_searches: int = 0
    fresh_matchings: int = 0
    residual_budget: int = 0
    cut_calls: int = 0
    cut_edge_volume: int = 0
    cut_depth: int = 0


def prepare(labels, distances, to_query, lipschitz=1, allowed=None, check_triangles=False):
    """labels[i] is (a_i,c_i). allowed contains the indices of usable observations."""
    n = len(labels)
    if (
        n != len(distances)
        or n != len(to_query)
        or any(len(row) != n for row in distances)
        or not 0 <= lipschitz < inf
    ):
        raise ValueError("Expected a square metric and a finite nonnegative Lipschitz bound.")
    ids = tuple(range(n) if allowed is None else allowed)
    if len(set(ids)) != len(ids) or any(
        not isinstance(i, Integral) or not 0 <= i < n for i in ids
    ):
        raise ValueError("Invalid allowed indices.")
    if any(not (-inf < a <= c < inf) for a, c in (labels[i] for i in ids)):
        raise ValueError("Expected finite closed observation intervals.")
    for i in ids:
        if not 0 <= to_query[i] < inf or distances[i][i] != 0:
            raise ValueError("Invalid distance or metric diagonal.")
    edges = []
    for u, i in enumerate(ids):
        for v in range(u):
            j = ids[v]
            d = distances[i][j]
            if (
                not 0 <= d < inf
                or d != distances[j][i]
                or not abs(to_query[i] - to_query[j]) <= d <= to_query[i] + to_query[j]
            ):
                raise ValueError("Inconsistent distances. Use exact units for numeric ties.")
            if check_triangles and any(d > distances[i][k] + distances[k][j] for k in ids):
                raise ValueError("Triangle inequality failed.")
            if labels[i][1] + lipschitz * d < labels[j][0]:
                edges.append((u, v))
            elif labels[j][1] + lipschitz * d < labels[i][0]:
                edges.append((v, u))
    return Problem(
        tuple(labels[i][0] - lipschitz * to_query[i] for i in ids),
        tuple(labels[i][1] + lipschitz * to_query[i] for i in ids),
        tuple(edges),
        ids,
    )


def _augment(out, active, left, right):
    """One augmenting path, from all exposed active left vertices (Berge)."""
    queue = deque(i for i, on in enumerate(active) if on and left[i] < 0)
    seen_left = set(queue)
    parent_right = {}
    while queue:
        u = queue.popleft()
        for v in out[u]:
            if not active[v] or v in parent_right or left[u] == v:
                continue
            parent_right[v] = u
            owner = right[v]
            if owner < 0:
                while v >= 0:
                    u = parent_right[v]
                    previous = left[u]
                    left[u], right[v] = v, u
                    v = previous
                return True
            if owner not in seen_left:
                seen_left.add(owner)
                queue.append(owner)
    return False


class _Matching:
    def __init__(self, out, active, stats, anchored):
        self.out = out
        self.anchored = anchored
        self.incoming = [[] for _ in out]
        if anchored:
            for u, neighbors in enumerate(out):
                for v in neighbors:
                    self.incoming[v].append(u)
        self.active = list(active)
        self.left = [-1] * len(out)
        self.right = [-1] * len(out)
        self.size = 0
        self.stats = stats

    def repair(self, attempts):
        for _ in range(attempts):
            self.stats.path_searches += 1
            if not _augment(self.out, self.active, self.left, self.right):
                break
            self.size += 1

    def repair_at_right(self, root):
        """Every new augmenting path ends at this exposed right vertex."""
        self.stats.path_searches += 1
        queue = deque([root])
        parent_left = {}
        while queue:
            v = queue.popleft()
            for u in self.incoming[v]:
                if not self.active[u] or self.left[u] == v or u in parent_left:
                    continue
                parent_left[u] = v
                partner = self.left[u]
                if partner >= 0:
                    queue.append(partner)
                    continue
                while u >= 0:
                    v = parent_left[u]
                    previous = self.right[v]
                    self.left[u], self.right[v] = v, u
                    u = previous
                self.size += 1
                return

    def insert(self, i):
        self.active[i] = True
        if self.anchored:
            # Both projected endpoints strictly respect the poset order.
            # The new vertex has no active successors, so only its right copy matters.
            self.repair_at_right(i)
            return
        # Inserting the two copies of i can raise matching cardinality by at most two.
        self.repair(2)

    def delete(self, i):
        self.active[i] = False
        if self.anchored:
            # The departing vertex has no active predecessors.
            assert self.right[i] < 0
            exposed = self.left[i]
            if exposed >= 0:
                self.left[i] = self.right[exposed] = -1
                self.size -= 1
                self.repair_at_right(exposed)
            return
        lost = 0
        v = self.left[i]
        if v >= 0:
            self.right[v] = self.left[i] = -1
            lost += 1
        u = self.right[i]
        if u >= 0:
            self.left[u] = self.right[i] = -1
            lost += 1
        self.size -= lost
        self.repair(lost)


def _hk_pairs(out, rows_on, columns_on):
    """Maximum matching on enabled row and column copies, with iterative layered DFS."""
    n = len(out)
    left = [-1] * n
    right = [-1] * len(columns_on)
    size = 0
    while True:
        depth = [-1] * n
        roots = [i for i, on in enumerate(rows_on) if on and left[i] < 0]
        queue = deque(roots)
        for i in roots:
            depth[i] = 0
        shortest = n + 1
        while queue:
            v = queue.popleft()
            if depth[v] >= shortest:
                continue
            for u in out[v]:
                if not columns_on[u]:
                    continue
                owner = right[u]
                if owner < 0:
                    shortest = min(shortest, depth[v] + 1)
                elif depth[owner] < 0:
                    depth[owner] = depth[v] + 1
                    queue.append(owner)
        if shortest > n:
            return size, left, right
        cursor = [0] * n
        for root in roots:
            if left[root] >= 0:
                continue
            path = [root]
            rights = []
            while path:
                v = path[-1]
                if cursor[v] == len(out[v]):
                    depth[v] = -1
                    path.pop()
                    if rights:
                        rights.pop()
                    continue
                u = out[v][cursor[v]]
                cursor[v] += 1
                if not columns_on[u]:
                    continue
                owner = right[u]
                if owner < 0:
                    if depth[v] + 1 == shortest:
                        for l, r in zip(path, rights + [u]):
                            left[l], right[r] = r, l
                        size += 1
                        break
                elif depth[owner] == depth[v] + 1 and depth[owner] < shortest:
                    path.append(owner)
                    rights.append(u)


def _fresh_hk(out, active):
    return _hk_pairs(out, active, active)[0]


def _merge(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(hi, result[-1][1]))
        else:
            result.append((lo, hi))
    return result


def solve(problem, budget, method="incremental", *, static_factory=None):
    """Return sorted, disjoint closed intervals and operation counters.

    'incremental' uses the ordered, single-root repair rule. 'generic' maintains a
    matching by unrestricted searches. 'rebuild' runs static Hopcroft--Karp at
    each geometrically eligible cell. With 'rebuild', static_factory(out) can
    supply a callable that returns the matching size for an active vertex mask.
    'parametric' uses nested cuts and rectangular Hopcroft--Karp matchings.
    'weighted' uses one maximum-weight partial matching (integer network simplex).
    'assignment' uses the SciPy sparse assignment implementation of the same theorem.
    All methods share the fixed-budget kernel.
    """
    if (
        not isinstance(budget, Integral)
        or budget < 0
        or method not in ("incremental", "generic", "rebuild", "parametric", "weighted", "assignment")
        or (static_factory is not None and method != "rebuild")
    ):
        raise ValueError("Expected a nonnegative integer budget and a supported method.")
    lower, upper, edges = problem.lower, problem.upper, problem.edges
    n = len(lower)
    stats = Stats(edges=len(edges))
    if budget >= n:
        return [(-inf, inf)], stats

    degree = [0] * n
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    forced = {i for i, d in enumerate(degree) if d > budget}
    stats.forced = len(forced)
    k = budget - len(forced)
    stats.residual_budget = k
    if k < 0:
        return [], stats
    rem = [i for i in range(n) if i not in forced]
    edges = [(i, j) for i, j in edges if i not in forced and j not in forced]
    stats.core_edges = len(edges)
    if len(edges) > budget * k:
        return [], stats
    lo = sorted((lower[i] for i in rem), reverse=True)[k]
    hi = sorted(upper[i] for i in rem)[k]
    if lo > hi:
        return [], stats
    if method in ("parametric", "weighted", "assignment"):
        from .parametric import solve_cells

        return solve_cells(lower, upper, rem, edges, lo, hi, k, stats, _hk_pairs, method), stats

    vertices = sorted({v for pair in edges for v in pair})
    local = {v: j for j, v in enumerate(vertices)}
    out = [[] for _ in vertices]
    for u, v in edges:
        out[local[u]].append(local[v])
    stats.core_vertices = len(vertices)
    inside = lambda i: lower[i] <= lo <= upper[i]
    active = [inside(i) for i in vertices]
    missing = sum(not inside(i) for i in rem)
    dynamic = None
    static_solver = static_factory(out) if static_factory is not None else None
    if method != "rebuild":
        dynamic = _Matching(out, active, stats, method == "incremental")
        dynamic.repair(k + 1)
        if dynamic.size > k:
            return [], stats
    # Untouched donors, including isolated vertices, still count in the budget.
    starts, ends = {}, {}
    for i in rem:
        if lo < lower[i] <= hi:
            starts.setdefault(lower[i], []).append(i)
        if lo <= upper[i] < hi:
            ends.setdefault(upper[i], []).append(i)
    points = sorted({lo, hi, *starts, *ends})
    found = []

    def feasible():
        stats.cells += 1
        if missing > k:
            return False
        if dynamic is None:
            stats.fresh_matchings += 1
            size = _fresh_hk(out, active) if static_solver is None else static_solver(active)
        else:
            size = dynamic.size
        return missing + size <= k

    for j, t in enumerate(points):
        for i in starts.get(t, ()):
            missing -= 1
            stats.changes += 1
            if i in local:
                vertex = local[i]
                active[vertex] = True
                if dynamic is not None:
                    dynamic.insert(vertex)
        if feasible():
            found.append((t, t))
        if j + 1 == len(points):
            break
        for i in ends.get(t, ()):
            missing += 1
            stats.changes += 1
            if i in local:
                vertex = local[i]
                active[vertex] = False
                if dynamic is not None:
                    dynamic.delete(vertex)
        if feasible():
            found.append((t, points[j + 1]))
    return _merge(found), stats


def minimax_radius(to_query, errors, budget, lipschitz=1):
    """Uniform pointwise recovery radius for symmetric report tolerances."""
    if (
        len(to_query) != len(errors)
        or not isinstance(budget, Integral)
        or budget < 0
        or not 0 <= lipschitz < inf
    ):
        raise ValueError("Invalid inputs to uniform radius.")
    if any(not 0 <= d < inf for d in to_query) or any(not 0 <= e < inf for e in errors):
        raise ValueError("Distances and radii must be finite and nonnegative.")
    costs = sorted(lipschitz * d + e for d, e in zip(to_query, errors))
    return costs[2 * budget] if len(costs) > 2 * budget else inf
