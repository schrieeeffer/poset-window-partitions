"""Exact minimum number of chain partitions for windows of one supplied event DAG."""
from functools import lru_cache
from operator import index

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, min_weight_full_bipartite_matching


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class WindowMatching:
    """Use a maximum-weight matching to test joint optimality on a subfamily."""

    def __init__(self, n, arcs, windows, backend="scipy"):
        self.n = n = index(n)
        if n < 0 or backend not in ("scipy", "networkx"):
            raise ValueError("Expected a nonnegative event count and a supported matching backend.")
        successors = [[] for _ in range(n)]
        for u, v in arcs:
            u, v = index(u), index(v)
            if not 0 <= u < v < n:
                raise ValueError("An arc must follow the supplied event order.")
            successors[u].append(v)
        reach = [0] * n
        for u in reversed(range(n)):
            for v in successors[u]:
                reach[u] |= (1 << v) | reach[v]
        self.queries = [tuple(map(index, w)) for w in windows]
        self.windows = list(dict.fromkeys(self.queries))
        member = [0] * n
        last = [-1] * n
        self.nu = []
        self.representatives = []
        signatures = {}
        for k, (a, b) in enumerate(self.windows):
            if not 0 <= a <= b < n:
                raise ValueError("Expected inclusive window endpoints within the event order.")
            size = b-a+1
            rows, cols = [], []
            local = (1 << (b+1)) - (1 << a)
            for i in range(a, b+1):
                member[i] |= 1 << k
                last[i] = max(last[i], b)
                targets = list(bits(reach[i] & local))
                rows.extend([i-a] * len(targets))
                cols.extend(j-a for j in targets)
            signature = tuple((u+a)*n+v+a for u,v in zip(rows,cols))
            representative = signatures.setdefault(signature,k)
            self.representatives.append(representative)
            if representative == k:
                matrix = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(size, size))
                match = maximum_bipartite_matching(matrix, perm_type="column")
                self.nu.append(int(np.count_nonzero(match >= 0)))
            else:
                self.nu.append(self.nu[representative])
        self.edges = [(i, j, member[i] & member[j]) for i in range(n) if last[i] > i
                      for j in bits(reach[i] & ((1 << (last[i]+1))-1))]
        self.active = sum(1 << k for k, val in enumerate(self.nu) if val and self.representatives[k] == k)
        self.backend = backend
        self.calls = 0
        self.cache = {0: True}

    def witness(self, mask):
        """Return the maximum total link count and the underlying matching."""
        self.calls += 1
        weighted = [(u, v, weight) for u,v,cover in self.edges
                    if (weight := (cover & mask).bit_count())]
        if not weighted:
            return 0, []
        n = self.n
        base = mask.bit_count() + 1
        if self.backend == "networkx" or n * base >= 2**48:
            import networkx as nx
            graph = nx.Graph()
            graph.add_weighted_edges_from((u,n+v,weight) for u,v,weight in weighted)
            pairs = nx.max_weight_matching(graph)
            links = sorted((min(i,j), max(i,j)-n) for i,j in pairs)
            return sum(graph[u][n+v]["weight"] for u,v in links), links
        # A private dummy column leaves a row unmatched. Positive costs keep every
        # stored edge, including single-vote links, in SciPy's sparse formulation.
        rows = list(range(n))
        cols = list(range(n, 2*n))
        costs = [base] * n
        for u, v, weight in weighted:
            rows.append(u)
            cols.append(v)
            costs.append(base-weight)
        matrix = csr_matrix((costs,(rows,cols)), shape=(n,2*n))
        left, right = min_weight_full_bipartite_matching(matrix)
        links = [(int(u),int(v)) for u,v in zip(left,right) if v<n]
        score = n*base-int(matrix[left,right].sum())
        return score, links

    def target(self, mask):
        return sum(self.nu[i] for i in bits(mask))

    def feasible(self, mask):
        if mask & ~self.active:
            canonical = 0
            for i in bits(mask):
                if self.nu[i]:
                    canonical |= 1 << self.representatives[i]
            mask = canonical
        if mask not in self.cache:
            score, _ = self.witness(mask)
            self.cache[mask] = score == self.target(mask)
        return self.cache[mask]

    def obstruction(self, mask):
        """Shrink a failing class to an inclusion-minimal failing subfamily."""
        items = list(bits(mask & self.active))
        core = mask & self.active
        block = max(1, len(items)//2)
        while block:
            for start in range(0, len(items), block):
                drop = sum(1 << i for i in items[start:start+block])
                candidate = core & ~drop
                if candidate != core and not self.feasible(candidate):
                    core = candidate
            items = list(bits(core))
            block //= 2
        return core

    def partition(self, mask):
        score, links = self.witness(mask)
        if score != self.target(mask):
            raise ValueError("The requested class has no common optimum.")
        successor = dict(links)
        targets = {v for _,v in links}
        chains = []
        for i in range(self.n):
            if i not in targets:
                chain = [i]
                while chain[-1] in successor:
                    chain.append(successor[chain[-1]])
                chains.append(chain)
        return chains


def color_cores(universe, cores, k):
    """Return a proper weak k-coloring, or None after exhausting the search."""
    involved = 0
    incident = {}
    for edge in cores:
        involved |= edge
        for i in bits(edge):
            incident.setdefault(i, []).append(edge)
    order = sorted(bits(involved), key=lambda i: (-len(incident[i]), i))
    colors = [0] * k

    used = [0] * (len(order)+1)
    choice = [-1] * len(order)
    pos = 0
    while 0 <= pos < len(order):
        v = order[pos]
        for c in range(choice[pos]+1, min(used[pos]+1, k)):
            new = colors[c] | (1 << v)
            if any(new & edge == edge for edge in incident[v]):
                continue
            colors[c] = new
            choice[pos] = c
            used[pos+1] = max(used[pos],c+1)
            pos += 1
            break
        else:
            choice[pos] = -1
            pos -= 1
            if pos >= 0:
                colors[choice[pos]] ^= 1 << order[pos]
    if pos < 0:
        return None
    colors[0] |= universe & ~involved
    return [color for color in colors if color]


def minimum_partitions(n, arcs, windows, *, backend="scipy"):
    """Return an optimal partition cover, its reusable obstructions and query assignments.

    Each core is a list of inclusive windows that cannot share one partition.
    Output assignments and widths follow the original order, including repeats.
    Global chain members use the original, zero-based event numbers.
    """
    model = WindowMatching(n, arcs, windows, backend)
    full = model.active
    distinct = model.windows
    cores = []
    if not distinct:
        groups = []
    elif model.feasible(full):
        groups = [full]
    else:
        cores.append(model.obstruction(full))
        groups = _cover_with_obstructions(model, cores)
    return partition_result(model, groups, cores)


def partition_result(model, groups, cores=()):
    """Expand compatible representative classes into event chains and original query answers."""
    distinct = model.windows
    full = model.active
    partitions = [model.partition(g) for g in groups]
    color = {i:c for c,g in enumerate(groups) for i in bits(g)}
    owner = {w:color[model.representatives[i]] if model.nu[i] else 0 for i,w in enumerate(distinct)}
    sizes = {w:w[1]-w[0]+1-val for w,val in zip(distinct,model.nu)}
    return dict(count=len(groups), partitions=partitions, assignment=[owner[w] for w in model.queries],
                widths=[sizes[w] for w in model.queries],
                cores=[[distinct[i] for i in bits(edge)] for edge in cores],
                matching_calls=model.calls, distinct_constraints=full.bit_count())


def _cover_with_obstructions(model, cores):
    upper = _greedy_cover(model)
    for k in range(2, len(upper)):
        while True:
            groups = color_cores(model.active, cores, k)
            if groups is None:
                break
            failing = [group for group in groups if not model.feasible(group)]
            if not failing:
                return groups
            cores.extend(model.obstruction(group) for group in failing)
    return upper


def _greedy_cover(model):
    """Extract served windows from a compromise matching, then try ordered first fit."""
    links_to_windows = {(u,v):mask for u,v,mask in model.edges}
    remaining = model.active
    cover = []
    while remaining:
        _, links = model.witness(remaining)
        scores = [0] * len(model.nu)
        for link in links:
            for i in bits(links_to_windows[link] & remaining):
                scores[i] += 1
        good = sum(1<<i for i in bits(remaining) if scores[i] == model.nu[i])
        if not good:
            good = remaining & -remaining
        cover.append(good)
        remaining ^= good
    if len(cover) <= 2:
        return cover
    ids = list(bits(model.active))
    for sequence in (ids, sorted(ids,key=lambda i:(-model.nu[i],i))):
        classes = []
        for i in sequence:
            bit = 1 << i
            for j,group in enumerate(classes):
                if model.feasible(group | bit):
                    classes[j] |= bit
                    break
            else:
                classes.append(bit)
                if len(classes) >= len(cover):
                    break
        else:
            cover = classes
            if len(cover) == 2:
                break
    return cover


def subset_optimum(model):
    """Exhaustive subset recurrence, intended for small numbers of distinct windows."""
    @lru_cache(None)
    def cover(mask):
        if model.feasible(mask):
            return 1
        first = mask & -mask
        rest = mask ^ first
        sub = rest
        best = mask.bit_count()
        while True:
            part = first | sub
            if part != mask and model.feasible(part):
                best = min(best, 1 + cover(mask ^ part))
                if best == 2:
                    break
            if not sub:
                break
            sub = (sub-1) & rest
        return best

    return cover(model.active) if model.windows else 0
