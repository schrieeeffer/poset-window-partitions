"""Render two journal-width figures from the seven-event proof and the recorded Montage cover."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.unicode_minus": False,
    "axes.labelcolor": "#243746", "text.color": "#152d3a", "font.size": 9,
})
INK, MUTED = "#152d3a", "#465d69"
RULE, GHOST = "#becacf", "#c4cdd1"
TEAL, TEAL_WASH = "#006e6d", "#e5f2ef"
RUST, RUST_WASH = "#9c4325", "#faeee5"
ASSIGNED, ALTERNATIVE, EXCESS = "#244d70", "#71aaa0", "#e5e8e8"
MONTAGE_HEIGHT = 120
WIDTH = 168  # mm, approximately the text width of the manuscript
WITNESS = [("A", (1, 29), 1, "o"), ("B", (4, 12), 3, "s"), ("C", (6, 11), 2, "D")]


def page(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0), frameon=False)
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, size=9, *, color=INK, align="left", weight="normal", family=None):
    return ax.text(x, y, s, va="center", ha=align, color=color, fontsize=size,
                   fontweight=weight, fontfamily=family, zorder=10, clip_on=False)


def line(ax, x0, y0, x1, y1, *, color=RULE, width=.65, z=1):
    ax.plot([x0, x1], [y0, y1], color=color, lw=width, solid_capstyle="round", zorder=z)


def subhead(ax, x, y, letter, title):
    label(ax, x, y, letter, 9.4, weight="bold", color=MUTED)
    label(ax, x + 6.2, y, title, 10.5, weight="bold")


def event(i):
    return rf"$x_{{{i}}}$"


def edge_tone(i):
    return {1: TEAL, 4: RUST}.get(i, INK)


def brace(ax, x0, x1, y, color, name):
    ax.plot([x0, x0, x1, x1], [y-1.2, y, y, y-1.2], color=color, lw=.9)
    label(ax, (x0+x1)/2, y+3.7, name, 9.2, color=color, align="center")


def path_figure():
    fig, ax = page(116)
    label(ax, 3.3, 5.6, "One matching cannot serve both leaves and their parent", 15.4,
          family="STIXGeneral", weight="bold")
    line(ax, 3.5, 11, 164.5, 11, width=.75)
    subhead(ax, 3.5, 17.3, "a", "Event order inside the clause")
    subhead(ax, 86.5, 17.3, "b", "Path of dependencies")
    line(ax, 82.9, 17, 82.9, 47.5, width=.5)
    event_order = [3, 1, 2, 5, 4, 0, 6]
    xs = [8.9 + 10.55*j for j in range(7)]
    for left, tone, wash in [(1, TEAL, TEAL_WASH), (3, RUST, RUST_WASH)]:
        ax.add_patch(FancyBboxPatch((xs[left]-4.4, 25), xs[left+1]-xs[left]+8.8, 8,
                                    boxstyle="round,pad=0,rounding_size=1.3",
                                    ec=tone, fc=wash, lw=.7, zorder=1))
    for x, i in zip(xs, event_order):
        label(ax, x, 28.9, event(i), 10.9, align="center")
    brace(ax, xs[1]-3.9, xs[2]+3.9, 35, TEAL, r"$L_2$")
    brace(ax, xs[3]-3.9, xs[4]+3.9, 35, RUST, r"$L_3$")
    brace(ax, xs[0]-3.8, xs[6]+3.8, 42.5, MUTED, r"Clause $C$ inside root $R$")

    xp = [91.3 + 11.25*j for j in range(7)]
    for i in range(6):
        u, v = (i, i+1) if i % 2 else (i+1, i)
        ax.add_patch(FancyArrowPatch((xp[u],30),(xp[v],30),arrowstyle="-|>",
                                     shrinkA=8.2,shrinkB=8.9,mutation_scale=6.7,
                                     color=edge_tone(i) if i in (1,4) else MUTED,
                                     lw=1.8 if i in (1,4) else .9))
    for i,x in enumerate(xp):
        ax.add_patch(Circle((x,30), 3.05, ec=INK, fc="white", lw=.78, zorder=3))
        label(ax, x, 29.9, event(i), 8.65, align="center")
    for i in (1,4):
        label(ax, (xp[i]+xp[i+1])/2, 24.2, rf"$e_{{{i}}}$", 10,
              color=edge_tone(i), align="center")
    label(ax, 87, 41.7, "Each edge joins two dependent events.", 8.6, color=MUTED)
    label(ax, 87, 46.2, "A matching uses each event at most once.", 8.6, color=MUTED)

    line(ax, 3.5, 52, 164.5, 52)
    subhead(ax, 3.5, 57.9, "c", "Largest matching under each requirement")
    cols = [52.5 + 10.9*j for j in range(7)]
    for i, x in enumerate(cols):
        label(ax, x, 66.4, event(i), 9.5, align="center", color=MUTED)
    label(ax, 143.5, 66.4, "Pairs", 8.4, color=MUTED, align="center", weight="bold")

    # O, E and J in the clause proof. Verify their optimality by complete enumeration.
    rows = [(r"Require $L_2$", {1}, {1,3,5}), (r"Require $L_3$", {4}, {0,2,4}),
            ("Require both", {1,4}, {1,4})]
    matchings = [{i for i in range(6) if mask >> i & 1}
                 for mask in range(1 << 6) if not (mask & (mask << 1))]
    for k, (name, forced, chosen) in enumerate(rows):
        y = 75 + 10.9*k
        best = max(len(m) for m in matchings if forced.issubset(m))
        assert chosen in matchings and forced.issubset(chosen) and len(chosen) == best
        if k == 2:
            ax.add_patch(FancyBboxPatch((3.2, y-4.5), 161.4, 9.1,
                                        boxstyle="round,pad=0,rounding_size=1.1",
                                        ec="none",fc="#eef2f4",zorder=0))
        label(ax, 5.6, y, name, 9.8, weight="bold" if k==2 else "normal")
        line(ax, cols[0], y, cols[-1], y, color=GHOST, width=.8)
        for i in chosen:
            line(ax, cols[i], y, cols[i+1], y,
                 color=edge_tone(i) if i in forced else INK, width=3.15, z=3)
        paired = {j for i in chosen for j in (i,i+1)}
        for j,x in enumerate(cols):
            tone = next((edge_tone(i) for i in forced if j in (i,i+1)), INK)
            ax.add_patch(Circle((x,y), 1.17, ec=tone if j in paired else MUTED,
                                fc=tone if j in paired else "white", lw=.85, zorder=4))
        label(ax, 143.5, y, str(best), 13.5, family="STIXGeneral", align="center", weight="bold")
    label(ax, 3.8, 108.7,
          r"Fixing both $e_1$ and $e_4$ leaves $x_0$, $x_3$ and $x_6$ with no edge between them.",
          9.25)
    return fig


def montage_values(project):
    data_path = project / "data/montage_cover.json"
    block = json.loads(data_path.read_text(encoding="utf8"))
    parts = block["partitions"]
    n = len(block["task_ids"])
    assert n == 32 and len(parts) == 3
    for part in parts:
        assert sorted(i for chain in part for i in chain) == list(range(n))

    assignments, choices = {}, {}
    for first, last, width, owner in block["windows"]:
        counts = [sum(any(first <= i <= last for i in chain) for chain in part) for part in parts]
        assert 0 <= owner < len(parts) and min(counts) == counts[owner] == width
        window = (first + 1, last + 1)
        assignments[window] = owner + 1
        choices[window] = tuple(i for i, value in enumerate(counts, 1) if value == width)

    assert set(choices) == set(combinations(range(1, n + 1), 2)) and len(block["windows"]) == 496
    certificate = block["witness"]
    assert [tuple(w) for w in certificate["windows_one_based"]] == [w for _, w, _, _ in WITNESS]
    assert all(item["joint"] + 1 == item["separate"] for item in certificate["pair_bounds"])
    for _, window, partition, _ in WITNESS:
        assert choices[window] == (partition,)
    return n, assignments, choices


def endpoint_map(fig, left, n, partition, assignments, choices):
    top, side = 24.8, 39.5
    grid = fig.add_axes([left / WIDTH, 1 - (top + side) / MONTAGE_HEIGHT,
                         side / WIDTH, side / MONTAGE_HEIGHT])
    cells, colors = [], []
    for (first, last), optimal in choices.items():
        cells.append([(last - .5, first - .5), (last + .5, first - .5),
                      (last + .5, first + .5), (last - .5, first + .5)])
        if assignments[first, last] == partition:
            colors.append(ASSIGNED)
        elif partition in optimal:
            colors.append(ALTERNATIVE)
        else:
            colors.append(EXCESS)
    grid.add_collection(PolyCollection(cells, facecolors=colors, edgecolors="white",
                                       linewidths=.14, antialiased=True))
    ticks = [1, 8, 16, 24, 32]
    grid.set(xlim=(.5, n + .5), ylim=(.5, n + .5), xticks=ticks, yticks=ticks, aspect="equal")
    for name, spine in grid.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color(MUTED)
        spine.set_linewidth(.65)
    grid.tick_params(axis="both", labelsize=7.8, colors=MUTED, length=2, pad=1.8)
    if partition == 1:
        grid.set_ylabel("First task", fontsize=8.6, labelpad=1.2)
    if partition == 2:
        grid.set_xlabel("Last task", fontsize=8.6, labelpad=1.3)

    name, (first, last), _, symbol = next(w for w in WITNESS if w[2] == partition)
    for x, y, edge in [(last, first, "white"), (3, 27, INK)]:
        grid.plot(x, y, marker=symbol, ms=2.75 if edge == "white" else 3.8,
                  markerfacecolor="none", markeredgecolor=edge, markeredgewidth=.66, zorder=5)
    grid.text(5.0, 27, rf"${name}=[{first},{last}]$", fontsize=8.8, va="center", color=INK)


def montage_figure(project):
    n, assignments, choices = montage_values(project)
    totals = Counter(assignments.values())
    sets = Counter(choices.values())
    sizes = Counter(map(len, choices.values()))
    fig, ax = page(MONTAGE_HEIGHT)
    label(ax, 3.4, 4.8, "Which partitions attain the width of each window?", 15.2,
          family="STIXGeneral", weight="bold")
    line(ax, 3.5, 9.4, 164.5, 9.4)
    subhead(ax, 3.5, 14, "a", "Windows by endpoint")
    for x, tone, name in [(59, ASSIGNED, "Assigned"), (88.5, ALTERNATIVE, "Also optimal"),
                          (124.2, EXCESS, "Uses extra chains")]:
        ax.add_patch(Rectangle((x, 12.7), 3.25, 2.6, facecolor=tone, edgecolor=MUTED, lw=.45))
        label(ax, x + 4.8, 14, name, 8.45)
    for partition, left in enumerate((13.1, 68.3, 123.3), 1):
        label(ax, left + 19.75, 21.0, rf"$P_{{{partition}}}$  ·  {totals[partition]} assigned",
              9.5, weight="bold", align="center")
        endpoint_map(fig, left, n, partition, assignments, choices)

    line(ax, 3.5, 75.0, 164.5, 75.0)
    subhead(ax, 3.5, 80.2, "b", "Exact sets of optimal partitions")
    keys = [subset for k in range(1, 4) for subset in combinations((1, 2, 3), k)]
    xs = (32, 51, 70, 91, 110, 129, 152)
    rows = (100.3, 105.1, 109.9)
    baseline = 96.0
    label(ax, 4.6, 90.5, "Windows", 8.6, weight="bold", color=MUTED)
    line(ax, 22, baseline, 163, baseline, width=.6)
    for i, y in enumerate(rows, 1):
        label(ax, 14.4, y, rf"$P_{i}$", 9.8, align="center")
    for subset, x in zip(keys, xs, strict=True):
        count = sets[subset]
        bar_height = 9.0 * count / max(sets.values())
        if count:
            ax.add_patch(Rectangle((x - 3.0, baseline - bar_height), 6, bar_height,
                                   ec="none", fc=ASSIGNED))
        label(ax, x, baseline - bar_height - 2.5, str(count), 9.1,
              align="center", weight="bold" if count else "normal")
        active_rows = [rows[i - 1] for i in subset]
        if len(active_rows) > 1:
            line(ax, x, min(active_rows), x, max(active_rows), color=INK, width=1.0, z=2)
        for i, y in enumerate(rows, 1):
            active = i in subset
            ax.add_patch(Circle((x, y), 1.06 if active else .6, ec=INK if active else "#a1b2bb",
                                fc=INK if active else "white", lw=.62, zorder=3))
    for i, (x0, x1, name) in enumerate([(25, 77, "One choice"), (85, 135, "Two choices"),
                                          (142, 162, "All three")], 1):
        line(ax, x0, 113.2, x1, 113.2, width=.55)
        label(ax, (x0 + x1) / 2, 116.8, f"{name} ({sizes[i]})", 8.2, align="center", color=MUTED)
    return fig


def export(fig, dest, stem, png):
    metadata = {"Title": stem.replace("_", " "), "CreationDate": None, "ModDate": None}
    fig.savefig(dest / (stem + ".pdf"), facecolor="white", metadata=metadata)
    if png:
        fig.savefig(dest / (stem + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=folder.parent)
    parser.add_argument("--output", type=Path, default=folder)
    parser.add_argument("--png", action="store_true", help="Also export 300-dpi previews.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(path_figure(), args.output, "seven_event_path", args.png)
    export(montage_figure(args.project), args.output, "montage_windows", args.png)

