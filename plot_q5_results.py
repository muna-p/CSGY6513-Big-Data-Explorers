"""Export Q5 result tables and publication figures from one evaluation directory."""

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from q5_experiments import COST_METRICS, QUALITY_METRICS


QUALITY_LABELS = {
    "column_coverage": "Coverage",
    "annotation_precision_micro": "Micro precision",
    "hit_rate": "Hit rate",
    "hit_rate_annotated": "Annotated hit rate",
    "predicted_types": "Predicted types",
}
RATE_METRICS = set(QUALITY_LABELS) - {"predicted_types"}
COST_LABELS = {"total_tokens": "Prediction tokens", "elapsed_seconds": "Prediction wall time (s)",
               "llm_calls": "Prediction calls"}
FIXED_COST_METRICS = ("total_tokens", "elapsed_seconds")
CASCADE_QUALITY_METRICS = ("column_coverage", "annotation_precision_micro", "hit_rate")
CASCADE_COST_METRICS = ("total_tokens", "elapsed_seconds", "llm_calls")
COLORS = {
    "native_cascade": "#3A4652",
    "random": "#527DA5",
    "length": "#B46D39",
    "character_pattern": "#347D6F",
    "both": "#527DA5",
    "histogram": "#B46D39",
    "magnitude": "#347D6F",
    "weighted": "#86668B",
}
MARKERS = {"native_cascade": "D", "random": "o", "length": "s", "character_pattern": "^", "both": "o",
           "histogram": "s", "magnitude": "^", "weighted": "D"}
DISPLAY_NAMES = {
    "native_cascade": "Native cascade",
    "random": "Random", "length": "Length-stratified", "character_pattern": "Character pattern",
    "both": "Both", "histogram": "Histogram", "magnitude": "Magnitude", "weighted": "Weighted",
}
META = [
    "dataset", "setting_id", "comparison", "comparison_group", "sampling_method",
    "sampling_budget", "budget_unit", "numerical_representation", "clustering_threshold",
]
COHORT = ["dataset", "comparison_group"]
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#66717c", "axes.labelcolor": "#26323d",
    "xtick.color": "#26323d", "ytick.color": "#26323d", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
}


def display(value):
    if pd.isna(value):
        return ""
    word = str(value)
    series = next((key for key in DISPLAY_NAMES if word.startswith(key + "_")), None)
    if series:
        return DISPLAY_NAMES[series] + word[len(series):].replace("_", " ")
    return DISPLAY_NAMES.get(word, word.replace("_", " "))


def legacy_summary(metrics, costs):
    """Adapt stage 1 outputs, whose method ID denotes one run."""
    quality = metrics.melt(
        id_vars=["method", "scope"], value_vars=list(QUALITY_LABELS),
        var_name="metric", value_name="mean",
    )
    if "dataset" in costs and costs["dataset"].nunique() == 1:
        quality["dataset"] = costs["dataset"].dropna().iloc[0]
    quality["setting_id"] = quality["method"]
    quality["sampling_method"] = quality["method"]
    quality["comparison"] = "pilot"
    quality["n_valid"] = quality["mean"].notna().astype(int)
    quality["std"] = float("nan")
    quality["statistic"] = "single_run"
    return quality


def unseeded_observations(data, measures, scope, category):
    unseeded = data.loc[data["seed"].isna()]
    index = [*META, "method", scope]
    observed = unseeded.melt(id_vars=index, value_vars=[name for name in measures if name in unseeded],
                             var_name="metric", value_name="mean").rename(columns={scope: "scope"})
    return observed.assign(category=category, n_seeds=pd.NA, n_valid=observed["mean"].notna().astype(int),
                           std=float("nan"), statistic="single_run")


def summary_data(run, metrics, costs):
    path = run / "seed_summary.csv"
    if path.is_file():
        seed_summary = pd.read_csv(path).assign(statistic="seed_mean")
        observed = [unseeded_observations(metrics, QUALITY_METRICS, "scope", "quality"),
                    unseeded_observations(costs, COST_METRICS, "phase", "cost")]
        summary = pd.concat([seed_summary, *(frame for frame in observed if not frame.empty)], ignore_index=True)
    else:
        summary = legacy_summary(metrics, costs)
    for name in META:
        if name not in summary:
            summary[name] = pd.NA
    if "method" not in summary:
        summary["method"] = pd.NA
    for name in ("mean", "std", "sampling_budget"):
        summary[name] = pd.to_numeric(summary[name], errors="raise")
    return summary


def save_figure(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def panels(metrics, heading, columns=None):
    columns = columns or len(metrics)
    rows = (len(metrics) + columns - 1) // columns
    fig, grid = plt.subplots(rows, columns, figsize=(max(4.45, 4.1 * columns), 3.45 * rows),
                             squeeze=False, layout="constrained")
    axes = list(grid.flat)
    title = fill(heading, width=38 * columns)
    fig.suptitle(title, x=0.035, ha="left", weight="semibold", fontsize=11.5)
    for axis, (_, name) in zip(axes, metrics):
        axis.set_ylabel(name)
        axis.grid(axis="y", color="#e5e8eb", linewidth=0.7)
        axis.set_axisbelow(True)
    for axis in axes[len(metrics):]:
        axis.remove()
    return fig, axes[:len(metrics)]


def draw_point(axis, x, row, series):
    style = next((key for key in COLORS if series == key or series.startswith(key + "_")), series)
    axis.errorbar(x, row["mean"], yerr=row["std"] if pd.notna(row["std"]) else None,
                  capsize=3, fmt=MARKERS.get(style, "o"), markersize=6.5,
                  color=COLORS.get(style, "#466378"), linewidth=1.2)


def note_spread(fig, data):
    if data["std"].notna().any():
        fig.supxlabel("Error bars show ±1 sample SD across seeds with valid values.",
                      fontsize=8.5, color="#566474")


def rate_scale(axis, data):
    values = data["mean"]
    spread = data["std"].fillna(0)
    axis.set_ylim(min(0, (values - spread).min()) - 0.035,
                  max(1, (values + spread).max()) + 0.055)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def category_figure(cohort, category, candidate_metrics, heading, output, name):
    requested = cohort.loc[cohort["metric"].isin(candidate_metrics)].dropna(subset=[category])
    data = requested.dropna(subset=["mean"])
    if data.empty:
        return
    if requested.duplicated([category, "metric"]).any():
        print(f"Skipped {name}: multiple settings share a plotted category. Set comparison_group to isolate controls.")
        return
    categories = list(dict.fromkeys(requested[category]))
    preferred = list(DISPLAY_NAMES)
    categories.sort(key=lambda word: (preferred.index(word) if word in preferred else len(preferred), word))
    labels = QUALITY_LABELS | COST_LABELS
    named = [(metric, labels[metric]) for metric in candidate_metrics if metric in data["metric"].values]
    fig, axes = panels(named, heading)
    for axis, (metric, _) in zip(axes, named):
        selected = data.loc[data["metric"] == metric].set_index(category)
        for index, label in enumerate(categories):
            if label in selected.index:
                draw_point(axis, index, selected.loc[label], label)
        labels = [fill(display(label), width=16 if len(categories) < 3 else 12,
                       break_long_words=False) for label in categories]
        axis.set_xticks(range(len(categories)), labels, fontsize=9.5)
        axis.set_xlim(-0.55, len(categories) - 0.45)
        if metric in RATE_METRICS:
            rate_scale(axis, selected)
    note_spread(fig, data)
    save_figure(fig, output, name)


def native_comparison_data(summary):
    native = summary["comparison"].eq("baseline")
    if not native.any():
        return summary.iloc[:0]
    controlled = summary["comparison"].eq("q2_fixed_budget") & summary["sampling_budget"].eq(10)
    quality = summary["scope"].eq("overall") & summary["metric"].isin(CASCADE_QUALITY_METRICS)
    costs = summary["scope"].eq("prediction_pipeline") & summary["metric"].isin(
        (*CASCADE_COST_METRICS, "input_tokens", "output_tokens"))
    data = summary.loc[(native | controlled) & (quality | costs)].copy()
    data["protocol"] = data["sampling_method"].where(data["comparison"].ne("baseline"), "native_cascade")
    return data


def native_figures(data, output):
    if data.empty:
        return
    # Use the pooled cohort when both collections are present. Per-collection results remain in the table.
    pooled = data.loc[data["dataset"].eq("ALL")]
    datasets = [("ALL", pooled)] if not pooled.empty else data.groupby("dataset")
    for dataset, group in datasets:
        if not group["protocol"].eq("native_cascade").any():
            continue
        comparison = "Native cascade and controlled B10" if group["protocol"].nunique() > 1 else "Native cascade"
        heading = cohort_label([dataset, comparison])
        suffix = "" if not pooled.empty else f"_{str(dataset).lower()}"
        category_figure(group, "protocol", CASCADE_QUALITY_METRICS, heading, output,
                        f"native_cascade_quality{suffix}")
        category_figure(group, "protocol", CASCADE_COST_METRICS, heading, output,
                        f"native_cascade_cost{suffix}")


def cohort_label(values):
    return " · ".join(display(value) for value in values if display(value))


def budget_data(cohort):
    quality = cohort.loc[(cohort["scope"] == "overall") & cohort["metric"].isin(RATE_METRICS)]
    tokens = cohort.loc[(cohort["scope"] == "prediction_pipeline") & (cohort["metric"] == "total_tokens")]
    return pd.concat([quality, tokens]).dropna(subset=["mean", "sampling_budget", "sampling_method"])


def budget_figure(cohort, heading, output, name):
    data = budget_data(cohort)
    if data["sampling_budget"].nunique() < 2:
        return
    if data.duplicated(["sampling_method", "sampling_budget", "metric"]).any():
        print(f"Skipped {name}: more than one result per strategy, budget and metric. Check comparison_group.")
        return
    labels = QUALITY_LABELS | COST_LABELS
    named = [(metric, labels[metric]) for metric in ("annotation_precision_micro", "hit_rate", "column_coverage",
                                                   "total_tokens") if metric in data["metric"].values]
    if not named:
        return
    fig, axes = panels(named, heading, columns=2 if len(named) >= 3 else None)
    budgets = sorted(data["sampling_budget"].unique())
    unit = data["budget_unit"].dropna()
    xlabel = f"Sample budget (values per {unit.iloc[0]})" if len(unit) else "Sample budget (values)"
    for index, (axis, (metric, _)) in enumerate(zip(axes, named)):
        selected = data.loc[data["metric"] == metric]
        for strategy, subset in selected.groupby("sampling_method"):
            color = COLORS.get(strategy, "#466378")
            marker = MARKERS.get(strategy, "o")
            indexed = subset.set_index("sampling_budget").reindex(budgets)
            # NaN values break lines across missing observations.
            axis.plot(budgets, indexed["mean"], marker=marker, color=color, label=display(strategy))
            for _, row in subset.dropna(subset=["std"]).iterrows():
                axis.errorbar(row["sampling_budget"], row["mean"], yerr=row["std"], fmt="none",
                              color=color, capsize=3, linewidth=1.2)
        axis.set_xlabel(xlabel)
        axis.set_xticks(budgets)
        if metric in RATE_METRICS:
            rate_scale(axis, selected)
        else:
            axis.ticklabel_format(style="plain", axis="y")
        if not index and selected["sampling_method"].nunique() > 1:
            axis.legend(frameon=False, loc="best")
    note_spread(fig, data)
    save_figure(fig, output, name)


def quality_cost_figure(cohort, heading, output, name):
    data = budget_data(cohort)
    if data["sampling_budget"].nunique() < 2 or data.duplicated(["setting_id", "metric"]).any():
        return
    tokens = data.loc[data["metric"] == "total_tokens", ["setting_id", "mean", "std"]]
    observed = data.merge(tokens, on="setting_id", suffixes=("", "_tokens"))
    named = [(metric, QUALITY_LABELS[metric]) for metric in ("annotation_precision_micro", "hit_rate")
             if metric in observed["metric"].values]
    if not named:
        return
    fig, axes = panels(named, heading)
    for index, (axis, (metric, _)) in enumerate(zip(axes, named)):
        selected = observed.loc[observed["metric"] == metric]
        for strategy, subset in selected.groupby("sampling_method"):
            color = COLORS.get(strategy, "#466378")
            axis.errorbar(subset["mean_tokens"], subset["mean"], xerr=subset["std_tokens"].fillna(0),
                          yerr=subset["std"].fillna(0), fmt=MARKERS.get(strategy, "o"), color=color,
                          capsize=2, markersize=5, alpha=0.9, label=display(strategy))
            for _, row in subset.iterrows():
                axis.annotate(f"{row['sampling_budget']:g}", (row["mean_tokens"], row["mean"]),
                              xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=color)
        axis.xaxis.set_major_formatter(lambda value, _: f"{value / 1000:g}")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_xlabel("Prediction tokens (thousands)")
        if not index:
            axis.legend(frameon=False, loc="best")
    fig.supxlabel("Point labels give the sampling budget. Error bars show ±1 sample SD across seeds.",
                  fontsize=8.5, color="#566474")
    save_figure(fig, output, name)


def dataset_figure(cohort, heading, output, name):
    quality = ["column_coverage", "annotation_precision_micro", "hit_rate"]
    data = cohort.loc[cohort["metric"].isin(quality) & (cohort["dataset"] != "ALL")].dropna(subset=["mean"])
    datasets = sorted(data["dataset"].unique())
    if len(datasets) != 2 or data.duplicated(["dataset", "sampling_method", "metric"]).any():
        return
    named = [(metric, QUALITY_LABELS[metric]) for metric in quality if metric in data["metric"].values]
    fig, axes = panels(named, heading)
    strategies = [strategy for strategy in MARKERS if strategy in data["sampling_method"].values]
    for axis_index, (axis, (metric, _)) in enumerate(zip(axes, named)):
        selected = data.loc[data["metric"] == metric]
        for index, dataset in enumerate(datasets):
            for position, strategy in enumerate(strategies):
                row = selected.loc[(selected["dataset"] == dataset) & (selected["sampling_method"] == strategy)]
                if row.empty:
                    continue
                row = row.iloc[0]
                color = COLORS[strategy]
                axis.errorbar(position + (index - 0.5) * 0.24, row["mean"],
                              yerr=row["std"] if pd.notna(row["std"]) else None,
                              fmt=MARKERS[strategy], color=color, markersize=6, capsize=2,
                              markerfacecolor=color if index == 0 else "white")
        axis.set_xticks(range(len(strategies)), [fill(display(strategy), width=12) for strategy in strategies])
        axis.set_xlim(-0.5, len(strategies) - 0.5)
        rate_scale(axis, selected)
        if not axis_index:
            for index, dataset in enumerate(datasets):
                axis.plot([], [], "o", color="#466378", markerfacecolor="#466378" if not index else "white",
                          label=dataset)
            axis.legend(frameon=False, loc="upper right")
    note_spread(fig, data)
    save_figure(fig, output, name)


def figures(summary, output):
    fixed = summary.loc[(summary["comparison"] == "q2_fixed_budget") & (summary["scope"] == "overall")]
    fixed_costs = summary.loc[(summary["comparison"] == "q2_fixed_budget")
                              & (summary["scope"] == "prediction_pipeline")
                              & summary["metric"].isin(FIXED_COST_METRICS)]
    controls = COHORT + ["sampling_budget", "budget_unit", "numerical_representation", "clustering_threshold"]
    for index, (settings, group) in enumerate(fixed.groupby(controls, dropna=False), 1):
        dataset, _, budget, unit, _, threshold = settings
        threshold_label = f"threshold {threshold}" if pd.notna(threshold) else ""
        heading = cohort_label([dataset, f"{budget:g} values per {unit}" if pd.notna(budget) and pd.notna(unit) else "",
                                threshold_label])
        quality = ["column_coverage", "annotation_precision_micro", "hit_rate"]
        category_figure(group, "sampling_method", quality, heading or "Fixed-budget sampling", output,
                        f"fixed_budget_sampling_{index:02d}")
    for index, (settings, group) in enumerate(fixed_costs.groupby(controls, dropna=False), 1):
        dataset, _, budget, unit, _, _ = settings
        heading = cohort_label([dataset, f"{budget:g} values per {unit}" if pd.notna(budget) and pd.notna(unit) else "",
                                "Prediction cost"])
        category_figure(group, "sampling_method", FIXED_COST_METRICS, heading, output,
                        f"fixed_budget_costs_{index:02d}")

    budget = summary.loc[summary["comparison"].isin(("q2_fixed_budget", "q3_budget"))]
    controls = COHORT + ["budget_unit", "numerical_representation", "clustering_threshold"]
    for index, (settings, group) in enumerate(budget.groupby(controls, dropna=False), 1):
        heading = cohort_label([settings[0], "Sampling budget"])
        budget_figure(group, heading, output, f"sampling_budget_{index:02d}")
        heading = cohort_label([settings[0], "Quality and prediction cost"])
        quality_cost_figure(group, heading, output, f"quality_prediction_cost_{index:02d}")

    controls = ["comparison_group", "sampling_budget", "budget_unit", "numerical_representation",
                "clustering_threshold"]
    for index, (settings, group) in enumerate(fixed.groupby(controls, dropna=False), 1):
        _, budget, unit, _, threshold = settings
        heading = cohort_label(["Dataset comparison", f"{budget:g} values per {unit}" if pd.notna(budget) else "",
                                f"threshold {threshold}" if pd.notna(threshold) else ""])
        dataset_figure(group, heading, output, f"dataset_sampling_comparison_{index:02d}")

    numerical = summary.loc[(summary["comparison"] == "q4_numerical") & (summary["scope"] == "numerical")]
    controls = COHORT + ["sampling_method", "sampling_budget", "budget_unit", "clustering_threshold"]
    for index, (settings, group) in enumerate(numerical.groupby(controls, dropna=False), 1):
        threshold = settings[-1]
        heading = cohort_label([settings[0], f"Numerical columns · threshold {threshold}" if pd.notna(threshold)
                                else "Numerical columns"])
        category_figure(group, "numerical_representation", ["column_coverage", "hit_rate"], heading,
                        output, f"numerical_representation_{index:02d}")

    pilot = summary.loc[(summary["comparison"] == "pilot") & (summary["scope"] == "overall")]
    for index, (dataset, group) in enumerate(pilot.groupby("dataset", dropna=False), 1):
        heading = cohort_label([dataset, "Two-table evaluation pilot"])
        category_figure(group, "sampling_method", ["annotation_precision_micro", "hit_rate"], heading,
                        output, f"pilot_quality_{index:02d}")


def tex_escape(text):
    symbols = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(symbols.get(ch, ch) for ch in str(text))


def booktabs(path, headers, rows, alignment):
    newline = " \\\\"
    content = [r"\begin{tabular}{@{}" + alignment + "@{}}", r"\toprule",
               " & ".join(map(tex_escape, headers)) + newline, r"\midrule"]
    content.extend(" & ".join(map(tex_escape, row)) + newline for row in rows)
    content += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def report_method(row):
    if row["comparison"] == "baseline":
        return DISPLAY_NAMES["native_cascade"]
    field = "numerical_representation" if row["comparison"] == "q4_numerical" else "sampling_method"
    return display(row[field])


def booktabs_quality(summary, output):
    quality = summary.loc[summary["metric"].isin(QUALITY_LABELS)]
    headings = ["Dataset", "Method", "Budget", "Scope", "Threshold"] + [
        f"{label} (%)" if metric in RATE_METRICS else label for metric, label in QUALITY_LABELS.items()
    ]
    rows = []
    for (_, scope, _, _), cell in quality.groupby(["dataset", "scope", "setting_id", "method"],
                                                 dropna=False, sort=False):
        first = cell.iloc[0]
        row = [display(first["dataset"]), report_method(first), display(first["sampling_budget"]), scope,
               display(first["clustering_threshold"])]
        indexed = cell.set_index("metric")
        for metric in QUALITY_LABELS:
            if metric not in indexed.index or pd.isna(indexed.loc[metric, "mean"]):
                row.append("--")
                continue
            mean = indexed.loc[metric, "mean"]
            std = indexed.loc[metric, "std"]
            if metric in RATE_METRICS:
                mean, std = mean * 100, std * 100
            row.append(f"{mean:.1f} ({std:.1f})" if pd.notna(std) else f"{mean:.1f}")
        rows.append(row)
    if rows:
        booktabs(output / "quality_table.tex", headings, rows, "llrlrrrrrr")


def booktabs_manual(manual, output):
    fields = ("manual_precision", "manual_recall", "manual_f1", "manual_hit_rate", "human_llm_agreement")
    headers = ["Dataset", "Method", "Reviewed", "Precision (%)", "Recall (%)", "F1 (%)",
               "Hit rate (%)", "Agreement (%)"]
    rows = []
    for _, row in manual.loc[manual["scope"] == "overall"].iterrows():
        values = [f"{row[field] * 100:.1f}" if pd.notna(row[field]) else "--" for field in fields]
        rows.append([display(row["dataset"]), display(row["method"]), row["reviewed_columns"], *values])
    if rows:
        booktabs(output / "manual_table.tex", headers, rows, "llrrrrrr")


def booktabs_prediction_cost(summary, output):
    metrics = {"input_tokens": "Input tokens", "output_tokens": "Output tokens", "total_tokens": "Total tokens",
               "elapsed_seconds": "Wall time (s)", "llm_calls": "Model calls"}
    prediction = summary.loc[(summary["scope"] == "prediction_pipeline") & summary["metric"].isin(metrics)]
    rows = []
    for _, data in prediction.groupby(["dataset", "setting_id", "method"], dropna=False, sort=False):
        first = data.iloc[0]
        row = [display(first["dataset"]), report_method(first), display(first["sampling_budget"])]
        data = data.set_index("metric")
        for metric in metrics:
            if metric not in data.index or pd.isna(data.loc[metric, "mean"]):
                row.append("--")
                continue
            mean, std = data.loc[metric, ["mean", "std"]]
            row.append(f"{mean:.1f} ({std:.1f})" if pd.notna(std) else f"{mean:.1f}")
        rows.append(row)
    if rows:
        booktabs(output / "prediction_cost_table.tex", ["Dataset", "Method", "Budget", *metrics.values()],
                 rows, "llrrrrrr")


def export_native_comparison(data, output, latex):
    if data.empty:
        return
    index = ["dataset", "protocol", "comparison_group", "setting_id", "sampling_budget", "budget_unit",
             "clustering_threshold", "statistic"]
    records = []
    for identity, values in data.groupby(index, dropna=False, sort=True):
        row = dict(zip(index, identity))
        for _, value in values.iterrows():
            for stat in ("mean", "std", "n_valid"):
                row[f"{value['metric']}_{stat}"] = value[stat]
        records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(output / "native_cascade_comparison.csv", index=False)
    if not latex:
        return
    labels = QUALITY_LABELS | COST_LABELS
    shown = (*CASCADE_QUALITY_METRICS, *CASCADE_COST_METRICS)
    headings = ["Dataset", "Prediction protocol", *(
        f"{labels[metric]} (%)" if metric in RATE_METRICS else labels[metric] for metric in shown)]
    rows = []
    for row in records:
        label = display(row["protocol"])
        if row["protocol"] != "native_cascade":
            label = f"Controlled {label} (B10)"
        cells = [row["dataset"], label]
        for metric in shown:
            mean, std = (row.get(f"{metric}_{stat}") for stat in ("mean", "std"))
            if pd.isna(mean):
                cells.append("--")
                continue
            if metric in RATE_METRICS:
                mean, std = mean * 100, std * 100
            cells.append(f"{mean:.1f} ({std:.1f})" if pd.notna(std) else f"{mean:.1f}")
        rows.append(cells)
    booktabs(output / "native_cascade_comparison.tex", headings, rows, "ll" + "r" * len(shown))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed Q5 evaluation directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--booktabs", action="store_true", help="Write LaTeX table fragments")
    args = parser.parse_args()
    metrics = pd.read_csv(args.run / "metrics.csv")
    costs = pd.read_csv(args.run / "costs.csv")
    summary = summary_data(args.run, metrics, costs)
    args.output.mkdir(parents=True, exist_ok=False)

    metrics.to_csv(args.output / "per_run_metrics.csv", index=False)
    costs.to_csv(args.output / "per_run_costs.csv", index=False)
    summary.to_csv(args.output / "summary_table.csv", index=False)
    run_info = args.run / "run_summary.json"
    if run_info.is_file():
        metadata = json.loads(run_info.read_text(encoding="utf-8-sig"))
        if not metadata.get("offline") and "shared_judge_cost" in metadata:
            pd.DataFrame([metadata["shared_judge_cost"]]).to_csv(args.output / "shared_judge_cost.csv", index=False)
    for name in ("manual_metrics.csv", "manual_agreement.csv"):
        path = args.run / name
        if path.is_file():
            manual = pd.read_csv(path)
            manual.to_csv(args.output / name, index=False)
            if args.booktabs and name == "manual_metrics.csv":
                booktabs_manual(manual, args.output)
    if args.booktabs:
        booktabs_quality(summary, args.output)
        booktabs_prediction_cost(summary, args.output)

    native = native_comparison_data(summary)
    export_native_comparison(native, args.output, args.booktabs)
    with plt.rc_context(STYLE):
        figures(summary, args.output)
        native_figures(native, args.output)
    print(f"Q5 tables and available figures: {args.output}")


if __name__ == "__main__":
    main()
