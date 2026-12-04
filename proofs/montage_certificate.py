"""Construct primal matchings and dual vertex prices for the three Montage windows."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fixed_partitions import WindowMatching
from algorithms.integer_partitions import Reference


def certificate():
    """Return the three pairwise incompatibility certificates with one-based task labels."""
    cover = json.loads((ROOT / "data/montage_cover.json").read_text(encoding="utf8"))
    blocks = json.loads((ROOT / "data/workflow_blocks.json").read_text(encoding="utf8"))["blocks"]
    graph = next(block for block in blocks if block["case"] == cover["case"])
    n, arcs, ids = graph["size"], graph["arcs"], cover["task_ids"]
    windows = [(0, 28), (3, 11), (5, 10)]
    model=WindowMatching(n,arcs,windows)
    reference=Reference(n,arcs,windows)
    cert=dict(task_ids=ids[:n],windows_one_based=[[a+1,b+1] for a,b in windows],
              widths=reference.widths,pair_bounds=[])
    for i,j in combinations(range(3),2):
        mask=(1<<i)|(1<<j)
        weight={(u,v):sum(a<=u<v<=b for a,b in (windows[i],windows[j]))
                for u in range(n) for v in reference.reach[u]}
        positive=[(uv,x) for uv,x in weight.items() if x]
        row,col=[],[]
        for r,((u,v),_) in enumerate(positive):
            row.extend((r,r)); col.extend((u,n+v))
        A=coo_matrix(([-1]*len(row),(row,col)),shape=(len(positive),2*n))
        opt=linprog(np.ones(2*n),A_ub=A,b_ub=[-x for _,x in positive],bounds=(0,None),method="highs-ds")
        assert opt.success
        prices=[int(round(x)) for x in opt.x]
        assert min(prices)>=0 and all(prices[u]+prices[n+v]>=x for (u,v),x in positive)
        score,links=model.witness(mask)
        assert len({u for u,_ in links})==len(links)==len({v for _,v in links})
        assert sum(weight[e] for e in links)==score==sum(prices)
        separate=model.target(mask)
        assert separate-score==1
        cert["pair_bounds"].append(dict(windows=[i+1,j+1],separate=separate,joint=score,
             matching_one_based=[[u+1,v+1] for u,v in links],
             row_prices={i+1:p for i,p in enumerate(prices[:n]) if p},
             column_prices={i+1:p for i,p in enumerate(prices[n:]) if p}))
    return cert


if __name__ == "__main__":
    proof = certificate()
    for pair in proof["pair_bounds"]:
        a, b = pair["windows"]
        print(f"Windows {a} and {b}: separate optimum {pair['separate']}, joint optimum {pair['joint']}")
