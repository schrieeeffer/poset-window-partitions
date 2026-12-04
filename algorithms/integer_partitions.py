"""Independent fixed-order reference: augmenting paths, then a direct integer program."""
from collections import defaultdict
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def closure(n, arcs):
    out = [[] for _ in range(n)]
    for u,v in arcs:
        out[u].append(v)
    reach = []
    for u in range(n):
        todo = list(out[u])
        visited = set()
        while todo:
            v = todo.pop()
            if v not in visited:
                visited.add(v)
                todo.extend(out[v])
        reach.append(visited)
    return reach


def cardinality(pairs):
    neighbors = defaultdict(list)
    for u,v in pairs:
        neighbors[u].append(v)
    owner = {}
    def augment(u, visited):
        for v in neighbors[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in owner or augment(owner[v], visited):
                owner[v] = u
                return True
        return False
    return sum(augment(u,set()) for u in neighbors)


class Reference:
    def __init__(self,n,arcs,queries):
        self.n = n
        self.windows = list(queries)
        self.reach = closure(n,arcs)
        local = {}
        active_sets = []
        self.window_classes = []
        self.widths = []
        for a,b in self.windows:
            edges = tuple((u,v) for u in range(a,b) for v in sorted(self.reach[u]) if v<=b)
            if edges not in local:
                if edges:
                    local[edges] = (cardinality(edges), len(active_sets))
                    active_sets.append(edges)
                else:
                    local[edges] = (0, None)
            local_size, index = local[edges]
            self.widths.append(b-a+1-local_size)
            self.window_classes.append(index)
        self.edges = sorted({e for active in local for e in active})
        edge_id = {e:i for i,e in enumerate(self.edges)}
        self.constraints = [([edge_id[e] for e in active], local[active][0]) for active in active_sets]
        self.out = defaultdict(list)
        self.into = defaultdict(list)
        for j,(u,v) in enumerate(self.edges):
            self.out[u].append(j)
            self.into[v].append(j)

    def verify(self, result):
        assert result["widths"] == self.widths
        assert len(result["assignment"]) == len(self.windows)
        assert len(result["partitions"]) == result["count"]
        assert all(0 <= label < result["count"] for label in result["assignment"])
        for partition in result["partitions"]:
            assert sorted(i for chain in partition for i in chain) == list(range(self.n))
            assert all(chain and all(v in self.reach[u] for u,v in zip(chain,chain[1:])) for chain in partition)
        for (a,b), label, width in zip(self.windows,result["assignment"],self.widths):
            measured = sum(any(a<=i<=b for i in chain) for chain in result["partitions"][label])
            assert measured == width

    def decision(self,k,timeout, *, cover=False):
        """Use one binary variable per partition and comparable pair, plus window assignments."""
        if not self.constraints:
            if cover and k >= int(bool(self.windows)):
                partitions = [[[i] for i in range(self.n)]] if self.windows else []
                return dict(count=len(partitions), partitions=partitions,
                            widths=list(self.widths), assignment=[0]*len(self.windows))
            return k>=int(bool(self.windows))
        if k == 0:
            return False
        e,h = len(self.edges),len(self.constraints)
        size = k*(e+h)
        row, col, data, lower, upper = [],[],[],[],[]
        def constraint(terms, lo, hi):
            for j,val in terms:
                row.append(len(lower))
                col.append(j)
                data.append(val)
            lower.append(lo)
            upper.append(hi)
        for c in range(k):
            for ids in [*self.out.values(), *self.into.values()]:
                if len(ids)>1:
                    constraint(((c*e+j,1) for j in ids),-np.inf,1)
        high = np.ones(size)
        for i,(ids,nu) in enumerate(self.constraints):
            assign = [k*e+i*k+c for c in range(k)]
            constraint(((j,1) for j in assign),1,1)
            for c,y in enumerate(assign):
                if c > i:
                    high[y] = 0
                    continue
                constraint([(y,nu), *((c*e+j,-1) for j in ids)],-np.inf,0)
        mat = coo_matrix((data,(row,col)),shape=(len(lower),size)).tocsc()
        with catch_warnings():
            filterwarnings("ignore",message="Unrecognized options detected")
            sol = milp(np.zeros(size), integrality=np.ones(size,dtype=int),
                       bounds=Bounds(np.zeros(size),high), constraints=LinearConstraint(mat,lower,upper),
                       options=dict(time_limit=max(0.01,timeout), mip_rel_gap=0, threads=1))
        if sol.status == 2:
            return False
        if sol.x is None:
            return None
        x = np.rint(sol.x)
        values = mat @ x
        assert np.all(x >= 0) and np.all(x <= high)
        assert np.all(values>=np.array(lower)) and np.all(values<=np.array(upper))
        if cover:
            partitions = []
            for c in range(k):
                successor = dict(self.edges[j] for j in np.flatnonzero(x[c*e:(c+1)*e]))
                has_predecessor = set(successor.values())
                chains = []
                for start in range(self.n):
                    if start in has_predecessor:
                        continue
                    chain = [start]
                    while chain[-1] in successor:
                        chain.append(successor[chain[-1]])
                    chains.append(chain)
                partitions.append(chains)
            choice = x[k*e:].reshape(h,k).argmax(axis=1).tolist()
            assignment = [choice[i] if i is not None else 0 for i in self.window_classes]
            return dict(count=k, partitions=partitions, widths=list(self.widths), assignment=assignment)
        return True

    def optimum(self,deadline, *, cover=False):
        if not self.windows:
            return self.decision(0, 0, cover=True) if cover else 0
        for k in range(1,len(self.constraints)+2):
            remaining = deadline-perf_counter()
            if remaining <= 0:
                return None
            ok = self.decision(k,remaining,cover=cover)
            if ok is None:
                return None
            if ok:
                return ok if cover else k
        raise AssertionError("Each window alone has an optimal partition.")
