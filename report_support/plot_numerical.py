"""Draw the historical matched-pair cosine plot from the saved measurements."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(source, output):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = {r["column_a"]: r for r in csv.DictReader(handle) if r["same_column_across_tables"] == "True"}
    order = ("both", "histogram", "magnitude", "weighted_50_50")
    styles = (
        ("NUMBER OF STUDENTS / SEATS FILLED", "Students / seats filled", "#176B83", "o"),
        ("NUMBER OF SECTIONS", "Sections", "#8A4A13", "s"),
        ("AVERAGE CLASS SIZE", "Average class size", "#4A507E", "^"),
    )
    with plt.rc_context({"font.size":10, "axes.spines.right":False, "axes.spines.top":False, "pdf.fonttype":42}):
        fig, ax=plt.subplots(figsize=(6.25,3.1),layout="constrained")
        for offset,(column,label,color,marker) in zip((-.16,0,.16),styles):
            ax.scatter([i+offset for i in range(len(order))],[float(rows[column][k]) for k in order],
                       label=label,color=color,marker=marker,s=42,zorder=4)
        ax.axhline(.75,lw=1,color="#666666",ls="--",label="Value threshold 0.75")
        ax.set_xticks(range(4),["Both","Histogram","Magnitude","Weighted\n(legacy)"])
        ax.set_ylim(.25,1.06)
        ax.set_ylabel("Cross-table cosine similarity")
        ax.set_title("Matched numerical columns in the NYC-E pilot",loc="left",fontweight="bold")
        ax.grid(axis="y",lw=.4,alpha=.30)
        ax.legend(loc="upper center",bbox_to_anchor=(.52,-.20),frameon=False,ncols=2,fontsize=9)
        fig.savefig(output,dpi=320)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

