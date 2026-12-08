"""Audit the text samples actually sent by the fixed subset-20 prediction runs."""

import argparse
from collections import defaultdict
import csv
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import pandas as pd

from run_expanded_campaign import DATASETS, METHODS, ROOT, RUNS, SEEDS


sys.path.insert(0, str(ROOT / "stratyper-main/src"))
from constants import NAN_VALUES


SCOPE = "subset-20"
BUDGETS = (5, 10, 20)
SAMPLE_PREFIX = "\n\nSample Text Values: "


def source_pools(manifest):
    paths = [ROOT / table["path"] for table in manifest["tables"]]
    tables = {path.name: path for path in paths}

    @cache
    def column_values(table, column):
        return {value for value in frame(table)[column].dropna().astype(str).unique() if value.strip()}

    @cache
    def frame(table):
        return pd.read_csv(tables[table], na_values=NAN_VALUES)

    @cache
    def pool(columns):
        return set().union(*(column_values(table, column) for table, column in columns))

    return pool


def read_samples(log, method, budget, seed, pool):
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    first_cluster = records[0]["cluster_columns"]
    # A resume before the CTD checkpoint can rerun the entire single-threshold pass.
    pass_starts = [
        index for index, record in enumerate(records)
        if record["attempt"] == 1 and record["cluster_columns"] == first_cluster
    ]
    latest_pass = pass_starts[-1]
    prompts = {}
    for index in range(latest_pass, len(records)):
        line_number, record = index + 1, records[index]
        sampling = record.get("ctd_sampling")
        location = f"{log}:{line_number}"
        sampled_text = record["prompt"].partition(SAMPLE_PREFIX)[2]
        if sampling is None:
            if sampled_text:
                raise ValueError(f"Missing structured sample for {location}")
            continue
        properties = (sampling["method"], sampling["budget_per_cluster"], sampling["seed"])
        if properties != (method, budget, seed):
            raise ValueError(f"Unexpected sampling settings at {location}: {properties}")

        group, = sampling["columns"]
        cluster = tuple(sorted(tuple(column) for column in record["cluster_columns"]))
        columns = tuple(sorted((member["table"], member["column"]) for member in group["columns"]))
        available = pool(columns)
        values = group["values"]
        selected = set(values)
        typed = set(group["typed_representatives"])
        if len(selected) != len(values) or len(values) != group["count"]:
            raise ValueError(f"Duplicate values or incorrect recorded count at {location}")
        if not typed <= selected <= available or len(values) != min(budget, len(available)):
            raise ValueError(f"Sample does not match the eligible source pool or budget at {location}")
        prompt_values, _ = json.JSONDecoder().raw_decode(sampled_text)
        if prompt_values != values:
            raise ValueError(f"Structured samples differ from the actual prompt at {location}")

        fingerprint = sha256(record["prompt"].encode("utf-8")).hexdigest()
        attempt = record["attempt"]
        if attempt > 1:
            previous = prompts[cluster]
            if previous["prompt_sha256"] != fingerprint or previous["model_attempts"] != attempt - 1:
                raise ValueError(f"Retry does not match its original prompt at {location}")
            previous["model_attempts"] = attempt
        else:
            if cluster in prompts:
                raise ValueError(f"Duplicate first attempt for a cluster at {location}")
            prompts[cluster] = {
                "source_columns": columns,
                "available_distinct_values": len(available),
                "samples": values,
                "actual_sample_count": len(values),
                "budget_utilization": len(values) / budget,
                "known_type_representatives": sorted(typed),
                "pool_below_budget": len(available) < budget,
                "model_attempts": 1,
                "ctd_pass": len(pass_starts),
                "prompt_sha256": fingerprint,
                "source_log": log.relative_to(ROOT).as_posix(),
                "source_line": line_number,
            }
    return prompts


def identity(dataset, method, budget, seed):
    return {"dataset": dataset, "method": method, "budget": budget, "seed": seed}


def run_metrics(prompts, phases, budget):
    samples = sum(prompt["actual_sample_count"] for prompt in prompts)
    slots = budget * len(prompts)
    input_tokens = sum(phase["input_tokens"] for phase in phases)
    output_tokens = sum(phase["output_tokens"] for phase in phases)
    return {
        "text_sampling_prompts": len(prompts),
        "actual_sample_count": samples,
        "mean_samples_per_prompt": samples / len(prompts) if prompts else None,
        "sample_budget_slots": slots,
        "budget_utilization": samples / slots if slots else None,
        "pool_below_budget_prompts": sum(prompt["pool_below_budget"] for prompt in prompts),
        "known_type_representative_count": sum(len(prompt["known_type_representatives"]) for prompt in prompts),
        "text_sampling_model_attempts": sum(prompt["model_attempts"] for prompt in prompts),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "runtime_seconds": sum(phase["elapsed_seconds"] for phase in phases),
        "model_calls": sum(phase["llm_calls"] for phase in phases),
    }


def seed_summary(run_rows):
    groups = defaultdict(list)
    for row in run_rows:
        groups[row["dataset"], row["method"], row["budget"]].append(row)
    metrics = list(run_metrics([], [], 1))
    for (dataset, method, budget), group in groups.items():
        for metric in metrics:
            values = [row[metric] for row in group if row[metric] is not None]
            yield {
                "dataset": dataset, "method": method, "budget": budget,
                "metric": metric, "n": len(values), "mean": mean(values) if values else None,
                "sample_sd": stdev(values) if len(values) > 1 else None,
            }


def matched_comparisons(samples_by_run, budgets):
    for dataset, method in product(DATASETS, METHODS):
        pairs = [
            ("budget", (left, seed), (right, seed))
            for seed, (left, right) in product(SEEDS, combinations(budgets, 2))
        ] + [
            ("seed", (budget, left), (budget, right))
            for budget, (left, right) in product(budgets, combinations(SEEDS, 2))
        ]
        for dimension, (left_budget, left_seed), (right_budget, right_seed) in pairs:
            left = samples_by_run[dataset, method, left_budget, left_seed]
            right = samples_by_run[dataset, method, right_budget, right_seed]
            if left.keys() != right.keys():
                raise ValueError(f"Different first-stage text clusters for paired {dataset}/{method} runs")
            for cluster in left:
                left_prompt, right_prompt = left[cluster], right[cluster]
                capacity = left_prompt["available_distinct_values"]
                if capacity != right_prompt["available_distinct_values"] or left_prompt["source_columns"] != right_prompt["source_columns"]:
                    raise ValueError(f"Different source pools for paired {dataset}/{method} runs")
                a, b = set(left_prompt["samples"]), set(right_prompt["samples"])
                yield {
                    "dataset": dataset, "method": method, "dimension": dimension,
                    "left_budget": left_budget, "right_budget": right_budget,
                    "left_seed": left_seed, "right_seed": right_seed, "cluster_columns": cluster,
                    "available_distinct_values": capacity, "left_count": len(a), "right_count": len(b),
                    "shared_sample_count": len(a & b), "jaccard": len(a & b) / len(a | b) if a | b else 1.0,
                    "same_sample_set": a == b,
                    "same_ordered_samples": left_prompt["samples"] == right_prompt["samples"],
                    "same_prompt": left_prompt["prompt_sha256"] == right_prompt["prompt_sha256"],
                    "pool_fits_both_budgets": capacity <= min(left_budget, right_budget),
                }


def comparison_summary(comparisons):
    dimensions = ("dataset", "method", "dimension", "left_budget", "right_budget")
    groups = defaultdict(list)
    for row in comparisons:
        groups[tuple(row[key] for key in dimensions)].append(row)
        groups[("ALL", *(row[key] for key in dimensions[1:]))].append(row)
    for key, group in groups.items():
        identical = sum(row["same_sample_set"] for row in group)
        yield {
            **dict(zip(dimensions, key)),
            "cluster_pairs": len(group), "different_sample_set_pairs": len(group) - identical,
            "same_sample_set_pairs": identical,
            "same_set_and_pool_fits_both": sum(row["same_sample_set"] and row["pool_fits_both_budgets"] for row in group),
            "same_ordered_sample_pairs": sum(row["same_ordered_samples"] for row in group),
            "same_prompt_pairs": sum(row["same_prompt"] for row in group),
            "mean_jaccard": mean(row["jaccard"] for row in group),
        }


def write_csv(path, rows):
    rows = list(rows)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else value
                for key, value in row.items()
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    args = parser.parse_args()
    budgets = sorted(set(args.budgets))
    base = ROOT / RUNS
    samples_by_run, costs, run_rows = {}, {}, []
    for dataset in DATASETS:
        manifest_path = base / "manifests" / f"{dataset}_{SCOPE}.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest_hash = sha256(manifest_bytes).hexdigest()
        pool = source_pools(json.loads(manifest_bytes))
        for method, budget, seed in product(METHODS, budgets, SEEDS):
            path = base / dataset / SCOPE / f"{method}_b{budget}_s{seed}"
            run = json.loads((path / "run_summary.json").read_text(encoding="utf-8"))
            key = (dataset, method, budget, seed)
            logged_key = (run["dataset_id"], run["method"], run["budget"], run["seed"])
            if logged_key != key or run["status"] != "complete" or run["manifest_sha256"] != manifest_hash:
                raise ValueError(f"Run or fixed manifest mismatch for {path}")
            samples_by_run[key] = read_samples(path / "logs_ctd.jsonl", method, budget, seed, pool)
            costs[key] = json.loads((path / "phase_costs.json").read_text(encoding="utf-8"))["prediction_pipeline"]
            run_rows.append({**identity(*key), **run_metrics(list(samples_by_run[key].values()), [costs[key]], budget)})
    for method, budget, seed in product(METHODS, budgets, SEEDS):
        keys = [(dataset, method, budget, seed) for dataset in DATASETS]
        prompts = [prompt for key in keys for prompt in samples_by_run[key].values()]
        run_rows.append({
            **identity("ALL", method, budget, seed),
            **run_metrics(prompts, [costs[key] for key in keys], budget),
        })

    paired = list(matched_comparisons(samples_by_run, budgets))
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "sampling_prompts.csv", (
        {**identity(*key), "cluster_columns": cluster, **prompt}
        for key, prompts in samples_by_run.items() for cluster, prompt in prompts.items()
    ))
    write_csv(output / "sampling_runs.csv", run_rows)
    write_csv(output / "sampling_seed_summary.csv", seed_summary(run_rows))
    write_csv(output / "sampling_comparisons.csv", paired)
    write_csv(output / "sampling_comparison_summary.csv", comparison_summary(paired))
    print(f"Audited {len(samples_by_run)} runs, {sum(map(len, samples_by_run.values()))} text CTD prompts and {len(paired)} matched pairs.")


if __name__ == "__main__":
    main()
