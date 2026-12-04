"""Find exact chain partitions for the workflow blocks in the study.

Run this file without arguments for the minima by family, or pass a case name
such as montage/middle/reverse/first to see the global chain partitions.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from algorithms.fixed_partitions import minimum_partitions


def solve_block(block):
    size = block["size"]
    windows = list(combinations(range(size), 2))
    return minimum_partitions(size, block["arcs"], windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", help="family/size/order/block")
    args = parser.parse_args()
    blocks = json.loads((ROOT / "data/workflow_blocks.json").read_text(encoding="utf8"))["blocks"]
    if args.case:
        block = next((row for row in blocks if row["case"] == args.case), None)
        if block is None:
            parser.error(f"unknown case {args.case}")
        answer = solve_block(block)
        print(f"{args.case} requires {answer['count']} partitions.")
        for i, chains in enumerate(answer["partitions"], start=1):
            print(f"P{i}:", chains)
        return

    counts = Counter()
    for block in blocks:
        family = block["case"].split("/")[0]
        counts[family, solve_block(block)["count"]] += 1
    print("Family         One  Two  Three")
    for family in sorted({name for name, _ in counts}):
        print(f"{family:14} {counts[family, 1]:3}  {counts[family, 2]:3}  {counts[family, 3]:5}")


if __name__ == "__main__":
    main()
