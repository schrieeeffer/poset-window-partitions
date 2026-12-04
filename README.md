# Chain partitions for windows of a partial order

How many global chain partitions does it take to serve every window of an ordered task graph? Each task gets one chain label per partition. A window can choose any partition, but the number of labels it sees must equal its *width*, the largest number of mutually incomparable tasks in that window. The solver finds the minimum number of partitions and returns the chains and each window’s choice.

## Try a six-task example

The examples below run with Python 3.11. From the repository root, install the versions used for the reported results.

```bash
python -m pip install numpy==1.26.4 scipy==1.10.1 networkx==3.1 matplotlib==3.7.1
```

```python
from algorithms.fixed_partitions import minimum_partitions

arcs = [(0, 4), (1, 3), (2, 3), (2, 4), (2, 5)]
windows = [(0, 5), (1, 4), (2, 3)]
answer = minimum_partitions(6, arcs, windows)

print(answer["widths"])  # [3, 2, 1]
print(answer["count"])   # 3
chains_for_first_window = answer["partitions"][answer["assignment"][0]]
```

Number the tasks from zero in a topological order. Each arc points from an earlier task to a later one, and each window includes both endpoints. Adding the arc `(0, 5)` to this example reduces the minimum to two partitions. Adding `(1, 4)` as well reduces it to one. The three window widths stay the same.

The [general solver](algorithms/fixed_partitions.py) tests whether windows can share a partition by weighted matching. Other implementations include the [subset-transform solver](algorithms/window_inclusion.py), the [two-partition algorithm for nested windows on a path forest](algorithms/window_paths.py) and the [direct integer model](algorithms/integer_partitions.py). For the endpoint-layer construction, use `dag_window_layers(..., backend="networkx")` with the packages above. [Endpoint-layer algorithm](algorithms/window_layers.py)

## Reproduce the workflow results

```bash
python proofs/workflow_partitions.py
python proofs/workflow_partitions.py montage/middle/reverse/first
python proofs/montage_certificate.py
```

Across 122 blocks from seven workflow families, 114 blocks need one partition, seven need two and one needs three. The three-partition case consists of the first 32 tasks of a Montage graph under reverse file-order priority. Its 496 windows are served by three partitions. The certificate gives three windows that are incompatible in pairs, proving that two partitions cannot suffice. The [Montage data](data/montage_cover.json) give the recorded assignment for every window.

## Draw the figures

```bash
python figures/draw_window_figures.py --output plots
python figures/draw_path_and_times.py --output plots
```

These commands write four vector PDFs from the included data. They show the seven-task construction, partition choices for the Montage windows, the four endpoint-parity cases on a path, and the paired solver timings. Add `--png` to either command for 300 dpi previews. The [timing data](data/paired_solver_times.csv) contain three runs of each solver on each of 54 blocks.

## License and workflow data

The original Python code is distributed under the [MIT License](LICENSE).

The [block inputs](data/workflow_blocks.json) were extracted from 21 Pegasus execution records. They include the source paths, revision and SHA-256 digests. The task graphs and original task identifiers in the two JSON files are derived from WfCommons WfInstances, whose upstream license is LGPL version 3. The chain assignments, mathematical certificates and solver timings were computed for this study. [WfInstances source snapshot](https://github.com/wfcommons/WfInstances/tree/cc98352dbab15b87d0968e3a4e1b7742b60f0ca1) · [Dataset DOI](https://doi.org/10.5281/zenodo.12510982) · [WfCommons framework paper](https://doi.org/10.1016/j.future.2021.09.043) · [Upstream license](data/WfInstances-LICENSE.txt)
