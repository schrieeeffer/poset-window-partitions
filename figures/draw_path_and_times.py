"""Draw the endpoint-parity proof display and the paired workflow timing figure."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from matplotlib.patches import Circle
from matplotlib.ticker import NullLocator

from draw_window_figures import INK, MUTED, RULE, RUST, TEAL, WIDTH, export, label, line, page, subhead


def parity_display():
    fig, ax = page(56)
    for x, tone, fill, text in ((15, RUST, RUST, r"Excluded $z$"),
                                (63, TEAL, "white", r"Admissible $z$")):
        ax.add_patch(Circle((x, 4.1), 1.22, ec=tone, fc=fill, lw=1))
        label(ax, x + 3.2, 4.1, text, 9.1)
    ax.plot([111, 111, 117, 117], [3.5, 4.8, 4.8, 3.5], lw=.85, color=MUTED)
    label(ax, 119.7, 4.1, r"Example segment $[l,r]$", 9.1)
    line(ax, 3, 8.2, 165, 8.2)
    line(ax, 84, 10.5, 84, 53, color=RULE, width=.55)
    line(ax, 3, 32.0, 81, 32.0, width=.55)
    line(ax, 87, 32.0, 165, 32.0, width=.55)

    endpoints = [(2, 6, r"$\varnothing$"), (2, 7, r"$z<r$"),
                 (3, 6, r"$z>l$"), (3, 7, r"$l<z<r$")]
    for i, (left, right, rule) in enumerate(endpoints):
        x0 = 3.4 + (i % 2) * 84.0
        top = 12.4 + (i // 2) * 22.5
        left_name = "Odd" if left % 2 else "Even"
        right_name = "odd" if right % 2 else "even"
        label(ax, x0 + 2, top, rf"{left_name} $l$, {right_name} $r$", 10.3, weight="bold")
        label(ax, x0 + 75.8, top, rule, 12.1, align="right", color=RUST)
        y = top + 5.8
        x_start, step = x0 + 6.3, 8.1
        line(ax, x_start, y, x_start + 8 * step, y, color="#b7c7ca", width=.8)
        for v in range(1, 8, 2):
            x = x_start + v * step
            line(ax, x, y - .56, x, y + .56, color="#91a8aa", width=.55)
        for z in range(0, 9, 2):
            # M_z is perfect on both sides of its sole unmatched vertex.
            edges = (*range(0, z, 2), *range(z + 1, 8, 2))
            missed = sum(left <= edge < right for edge in edges) < (right - left + 1) // 2
            x = x_start + z * step
            ax.add_patch(Circle((x, y), 2.20, ec=RUST if missed else TEAL,
                                fc=RUST if missed else "white", lw=.95, zorder=3))
            label(ax, x, y, str(z), 8.45, align="center", color="white" if missed else INK)
        xleft, xright = x_start + left * step, x_start + right * step
        ax.plot([xleft, xleft, xright, xright], [y + 3, y + 4.5, y + 4.5, y + 3],
                lw=.85, color=MUTED)
        label(ax, (xleft + xright) / 2, y + 7.3, rf"$[{left},{right}]$", 8.8,
              align="center", color=MUTED)
    return fig


def case_medians(source):
    methods = ("matching-and-cuts", "direct-integer-program")
    samples, minima = defaultdict(dict), {}
    with source.open(encoding="utf8", newline="") as handle:
        for row in csv.DictReader(handle):
            case, method = row["case"], row["method"]
            repeat, k, seconds = int(row["repeat"]), int(row["minimum"]), float(row["seconds"])
            if method not in methods or repeat not in (1, 2, 3) or k not in (1, 2, 3):
                raise ValueError(f"Unexpected timing row for {case}")
            if not isfinite(seconds) or seconds <= 0 or minima.setdefault(case, k) != k:
                raise ValueError(f"Inconsistent timing or optimum for {case}")
            if repeat in samples[case, method]:
                raise ValueError(f"Duplicate timing for {case}, {method}, repetition {repeat}")
            samples[case, method][repeat] = seconds * 1000

    points = defaultdict(list)
    for case, k in sorted(minima.items()):
        pair = [samples[case, method] for method in methods]
        if any(set(s) != {1, 2, 3} for s in pair):
            raise ValueError(f"Missing paired measurements for {case}")
        match_ms, integer_ms = (median(s.values()) for s in pair)
        points[k].append((match_ms, integer_ms))
    if [len(points[k]) for k in (1, 2, 3)] != [46, 7, 1]:
        raise ValueError("The original timing cohort has 46, 7 and 1 blocks in the three classes.")
    return points


def clean_axes(axis):
    for name, spine in axis.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color(MUTED)
        spine.set_linewidth(.75)
    axis.tick_params(axis="both", colors=MUTED, labelsize=8.3, length=2.8, pad=3)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_axisbelow(True)


def paired_times(source):
    groups = case_medians(source)
    styles = {1: ("o", "#3d6685", "white"), 2: ("^", TEAL, "#76b8ae"),
              3: ("D", RUST, "#d78057")}
    height = 85
    fig, panel = page(height)
    subhead(panel, 3.2, 4.7, "a", "Paired running times")
    subhead(panel, 87.4, 4.7, "b", "Time ratio by partition count")
    line(panel, 3.3, 9.0, 164.7, 9.0)
    for k, x in zip((1, 2, 3), (5.2, 32.8, 60.8)):
        marker, edge, fill = styles[k]
        panel.plot(x, 14.0, marker=marker, ms=4.8, mfc=fill, mec=edge, mew=.95)
        label(panel, x + 2.4, 14.0, f"{k} partition" + ("s" if k > 1 else ""), 8.3)
    label(panel, 94.0, 14.0, "Each tick is a block. Large symbols mark medians.",
          8.1, color=MUTED)

    side, top, left = 54, 19.5, 20.4
    both = fig.add_axes([left / WIDTH, 1 - (top + side) / height, side / WIDTH, side / height])
    both.set_xscale("log")
    both.set_yscale("log")
    lower, upper = 3.1, 6500
    both.set(xlim=(lower, upper), ylim=(lower, upper), aspect="equal")
    tick = [5, 50, 500, 5000]
    tick_labels = ["5", "50", "500", "5,000"]
    both.set_xticks(tick, labels=tick_labels)
    both.set_yticks(tick, labels=tick_labels)
    clean_axes(both)
    both.grid(color="#e1e7e8", linewidth=.55)
    both.plot([lower, upper], [lower, upper], linestyle=(0, (4, 3)), color="#566e7a", lw=.95, zorder=1)
    both.text(7.7, 11.9, "Equal time", fontsize=7.7, color=MUTED, rotation=45,
              ha="left", va="bottom", rotation_mode="anchor")
    both.set_xlabel("Matching and coloring (ms)", fontsize=9.1, labelpad=2.5)
    both.set_ylabel("Direct integer model (ms)", fontsize=9.1, labelpad=2.5)
    for k, cases in groups.items():
        marker, edge, fill = styles[k]
        x, y = zip(*cases)
        both.scatter(x, y, marker=marker, facecolors=fill, edgecolors=edge,
                     s={1: 14, 2: 26, 3: 31}[k], linewidths=.8, zorder=2+k)

    x0, right, graph_height = 105.2, 163.7, 47.2
    ratio_axis = fig.add_axes([x0 / WIDTH, 1 - (top + side) / height,
                               (right - x0) / WIDTH, graph_height / height])
    ratio_axis.set_xscale("log")
    ratio_axis.set(xlim=(.083, 6.5), ylim=(-.52, 2.62))
    ratio_axis.set_yticks([2, 1, 0], labels=["1  (46)", "2  (7)", "3  (1)"])
    ratio_axis.set_xticks([.1, .25, .5, 1, 2, 5], labels=["0.1", "0.25", "0.5", "1", "2", "5"])
    clean_axes(ratio_axis)
    ratio_axis.spines["left"].set_visible(False)
    ratio_axis.tick_params(axis="y", length=0, pad=3)
    ratio_axis.grid(axis="x", color="#e1e7e8", linewidth=.5)
    ratio_axis.axvline(1, lw=.95, color="#566e7a", linestyle=(0, (4, 3)), zorder=1)
    ratio_axis.set_xlabel("Integer time / matching time", fontsize=9.1, labelpad=2.5)
    label(panel, x0 - 14.1, 21.1, "Partitions", 8.45, color=MUTED, weight="bold")
    label(panel, right, 21.1, "Matching faster above 1", 8.05, color=MUTED, align="right")
    for k, cases in groups.items():
        ratios = sorted(integer_ms / match_ms for match_ms, integer_ms in cases)
        y = 3 - k
        marker, edge, fill = styles[k]
        ratio_axis.hlines(y, ratios[0], ratios[-1], color=edge, linewidth=1.65, zorder=3)
        ratio_axis.plot(ratios, [y] * len(ratios), linestyle="none", marker="|",
                        color=edge, ms=5.4, mew=.65, zorder=4)
        middle = median(ratios)
        ratio_axis.plot(middle, y, marker=marker, mfc=fill, mec=edge, ms=6.05, mew=1.05, zorder=5)
        ratio_axis.annotate(f"{middle:.2f}", (middle, y), xytext=(0, 6.4),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=9, color=edge, weight="bold")
    return fig


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=directory.parent)
    parser.add_argument("--output", type=Path, default=directory)
    parser.add_argument("--png", action="store_true", help="Also export print-resolution previews.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(parity_display(), args.output, "path_endpoint_parity", args.png)
    chart = paired_times(args.project / "data/paired_solver_times.csv")
    export(chart, args.output, "paired_solver_times", args.png)

