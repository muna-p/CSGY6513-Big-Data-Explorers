"""Redraw the tail-quota paired-delta figure at single-column width for the
ACM submission version. Reads the existing audit outputs only.
Usage: python plot_tail_column.py <tail_dir> <output.pdf>"""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

tail, out = sys.argv[1], sys.argv[2]
def read(name):
    with open(f"{tail}/{name}", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
pairs, summaries = read("tail_quality_pairs.csv"), read("tail_quality_summary.csv")
metrics = ("annotation_precision_micro", "hit_rate")
dataset_names, labels = ("NYC-E", "NYC-CG", "ALL"), ("NYC-E", "NYC-CG", "Pooled")
seed_styles = {"42": ("#37668D", "o", -.12), "21": ("#397A68", "s", 0), "84": ("#9C5838", "^", .12)}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.55), sharey=True, layout="constrained")
for axis, metric, title in zip(axes, metrics, ("Textual precision", "Textual hit rate")):
    axis.axhline(0, color="#9A9CA0", linewidth=.8)
    for pos, ds in enumerate(dataset_names):
        row = next(r for r in summaries if (r["dataset"], r["scope"], r["metric"]) == (ds, "textual", metric))
        axis.errorbar(pos + .27, 100 * float(row["mean_paired_delta"]), yerr=100 * float(row["sample_sd_delta"]),
                      fmt="D", color="#222222", capsize=2.5, linewidth=1.1, markersize=3.5)
        for r in pairs:
            if (r["dataset"], r["scope"], r["metric"]) == (ds, "textual", metric):
                color, marker, off = seed_styles[r["seed"]]
                axis.scatter(pos + off, 100 * float(r["delta"]), c=color, marker=marker, s=18, zorder=3)
    axis.set_xticks(range(3), labels)
    axis.set_xlim(-.4, 2.5)
    axis.set_title(title)
    axis.grid(axis="y", color="#EBEDF0", linewidth=.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Tail quota minus control (pp)")
handles = [Line2D([0], [0], marker=m, color=c, lw=0, markersize=4.5, label=f"Seed {s}") for s, (c, m, _) in seed_styles.items()]
handles.append(Line2D([0], [0], marker="D", color="#222222", lw=0, markersize=4, label="Mean ± SD"))
fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7, handletextpad=.2, columnspacing=.8)
fig.savefig(out, bbox_inches="tight", facecolor="white")
