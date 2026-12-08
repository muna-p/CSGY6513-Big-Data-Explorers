"""Evaluate existing StraTyper predictions with a single shared judge per column."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import pickle
import random
import sys
from time import monotonic

import pandas as pd
import yaml

from q5_costs import method_costs
from q5_experiments import COST_METRICS, SETTING_FIELDS, experiment_settings, summarize_seeds
from q5_judge import Judge, build_request, judge_options, request_capacity
from q5_metrics import (label_inventory, metrics_summary, pooled_prediction_costs, ratio,
                        scope_metrics, shared_cost)
from q5_manual import evaluate_manual, normalize as label_key

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "stratyper-main" / "src"))
from constants import NAN_VALUES

DEFAULT_CONFIG = "stratyper-main/config/q5_nyce_pilot.yaml"
KEY_FIELDS = ("dataset", "table", "column")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def labels_from(raw):
    values = [raw] if isinstance(raw, str) else (raw or [])
    return sorted({label_key(value) for value in values if isinstance(value, str)}
                  - {"", "none"})


def pick_rows(indices, count, seed, key, purpose):
    generator = random.Random(json_text([seed, *key, purpose]))
    return sorted(generator.sample(indices, min(count, len(indices))))


def column_evidence(frame, key, metadata, sampling):
    column = key[2]
    seed = sampling["seed"]
    max_chars = sampling["max_value_chars"]
    values = frame[column].dropna()
    nonblank = values[values.map(lambda value: bool(str(value).strip()))]
    distinct = nonblank.drop_duplicates()
    value_rows = pick_rows(list(distinct.index), sampling["sample_values"], seed, key, "values")
    context_rows = pick_rows(list(nonblank.index), sampling["context_rows"], seed, key, "context")
    columns = list(frame.columns)
    position = columns.index(column)
    nearest = sorted(range(len(columns)), key=lambda i: (abs(i - position), i))
    selected = sorted(nearest[:sampling["max_context_columns"]])
    context_columns = [columns[i] for i in selected]

    def display(value):
        return None if pd.isna(value) else str(value)[:max_chars]

    return {
        **dict(zip(KEY_FIELDS, key)),
        "description": metadata.get("description"),
        "extra_info": metadata.get("extra_info"),
        "context_columns": context_columns,
        "context_rows": [
            {"data_row": int(i) + 1, "values": [display(frame.at[i, col]) for col in context_columns]}
            for i in context_rows
        ],
        "value_samples": [
            {"data_row": int(i) + 1, "value": display(frame.at[i, column])}
            for i in value_rows
        ],
    }


def load_scope(datasets, sampling, expected_inputs=None):
    scope, source_paths = {}, set()
    for dataset in datasets:
        if dataset["id"] == "ALL":
            raise ValueError("Use a dataset ID other than the pooled scope label ALL.")
        for table in dataset["tables"]:
            data_path = (ROOT / table["data"]).resolve()
            source_paths.add(data_path)
            frame = pd.read_csv(data_path, na_values=NAN_VALUES)
            descriptions = {}
            if table.get("metadata"):
                meta_path = (ROOT / table["metadata"]).resolve()
                source_paths.add(meta_path)
                metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                descriptions = {item["column_name"]: item for item in metadata}
            if expected_inputs is not None:
                files = expected_inputs.setdefault(dataset["id"], defaultdict(list))
                files["data_directory"].append(data_path)
                if table.get("metadata"):
                    files["metadata_directory"].append(meta_path)
            for column in frame:
                key = (dataset["id"], data_path.name, column)
                if key in scope:
                    raise ValueError(f"Duplicate target column: {key}")
                dtype = frame[column].dtype
                kind = "other" if pd.api.types.is_bool_dtype(dtype) else "numerical" if pd.api.types.is_numeric_dtype(dtype) else "textual"
                scope[key] = kind, column_evidence(frame, key, descriptions.get(column, {}), sampling)
    if not scope:
        raise ValueError("Configure at least one target column.")
    return scope, source_paths


def fingerprint(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_methods(methods, scope, experiments=None, expected_inputs=None):
    methods_by_id, inputs, costs, source_runs = {}, set(), [], set()
    dataset_ids = {key[0] for key in scope}
    for method in methods:
        name = method["id"]
        if name in methods_by_id or not method["runs"] or set(method["runs"]) - dataset_ids:
            raise ValueError(f"Experiment IDs must be unique and each run needs a configured dataset: {name}")
        annotations, directories = {}, {}
        for dataset, source in method["runs"].items():
            directory = (ROOT / source["directory"]).resolve()
            config_path = (ROOT / source["config"]).resolve() if source.get("config") else directory / "pilot_config.yaml"
            prediction_path = directory / "all_annotations.pickle"
            inputs.add(prediction_path)
            inputs.update(directory.glob("*.log"))
            inputs.update(directory.glob("logs_*.jsonl"))
            inputs.update(path for filename in ("token_usage.txt", "phase_costs.json")
                          if (path := directory / filename).is_file())
            if config_path.is_file():
                inputs.add(config_path)
            elif source.get("config"):
                raise FileNotFoundError(config_path)
            run_config = (yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}) if config_path.is_file() else {}
            declared = method.get("settings", {}) | source.get("settings", {})
            directories[dataset] = directory
            source_runs.add(directory)
            for field in ("data_directory", "metadata_directory"):
                if field in source and expected_inputs is not None:
                    source_folder = (ROOT / source[field]).resolve()
                    expected_files = expected_inputs[dataset][field]
                    if field == "data_directory" and {file.name for file in source_folder.glob("*.csv")} != {
                            file.name for file in expected_files}:
                        raise ValueError(f"{name} / {dataset}: input CSV inventory differs: {source_folder}")
                    for expected in expected_files:
                        actual = source_folder / expected.name
                        if fingerprint(actual) != fingerprint(expected):
                            raise ValueError(f"{name} / {dataset}: input file differs from the evaluation scope: {actual}")
                        inputs.add(actual)
            # Only use trusted pickles produced by this team.
            with prediction_path.open("rb") as handle:
                data = pickle.load(handle)
            for table, named in data.items():
                for column, raw in named.items():
                    key = (dataset, table, column)
                    if key not in scope:
                        raise ValueError(f"{prediction_path} contains a column outside the target scope: {key}")
                    annotations[key] = raw
            cost_options = {}
            summary_path = directory.parent / "pipeline_summary.json"
            if source.get("pipeline_summary"):
                summary_path = (ROOT / source["pipeline_summary"]).resolve()
                if not summary_path.is_file():
                    raise FileNotFoundError(summary_path)
            if summary_path.is_file():
                inputs.add(summary_path)
                cost_options["pipeline_summary_path"] = summary_path
            run_costs = method_costs(name, directory, config_path, **cost_options)
            keys = ("budget_unit", "sampling_method", "seed", "sampling_budget")
            profiles = [dict(zip(keys, profile)) for row in run_costs
                        for profile in json.loads(row.get("observed_sampling_profiles_json") or "[]")]
            if len(profiles) == 1:
                for field, value in profiles[0].items():
                    if value is not None:
                        declared.setdefault(field, value)
            settings = experiment_settings(run_config, declared)
            for profile in profiles:
                if any(value is not None and settings[field] is not None and value != settings[field]
                       for field, value in profile.items()):
                    raise ValueError(f"{name} / {dataset}: logged CTD sampling does not match experiment settings: {profile}")
            if experiments is not None:
                experiments[name, dataset] = {"method": name, "dataset": dataset, "source_run": str(directory),
                                              "source_config": str(config_path) if config_path.is_file() else None,
                                              **settings}
            for row in run_costs:
                costs.append({"dataset": dataset, "source_run": str(directory), **settings, **row})
        methods_by_id[name] = annotations, directories
    if not methods_by_id:
        raise ValueError("Configure at least one method.")
    if dataset_ids - {dataset for _, directories in methods_by_id.values() for dataset in directories}:
        raise ValueError("Every dataset needs at least one experiment run.")
    return methods_by_id, inputs, costs, source_runs


def judge_columns(scope, methods, judge, trace, offline_judge_settings=None):
    options = judge_options(offline_judge_settings) if offline_judge_settings is not None else None
    details, records = [], []
    for key, (kind, evidence) in scope.items():
        raw = {name: annotations.get(key) for name, (annotations, directories) in methods.items()
               if key[0] in directories}
        labels = {name: labels_from(values) for name, values in raw.items()}
        candidates = sorted(set().union(*labels.values()))
        if candidates and judge:
            record = judge.evaluate(evidence, {label: label for label in candidates})
        else:
            record = {"status": "offline" if candidates else "skipped",
                      "cache_hit": False, "called": False, "cache_key": None,
                      "decisions": dict.fromkeys(candidates)}
            if candidates and options is not None:
                _, request = build_request(offline_judge_settings.get("model", "qwen2.5:3b"), options,
                                           evidence, {label: label for label in candidates})
                record["request_capacity"] = request_capacity(request, options)
        record = {**dict(zip(KEY_FIELDS, key)), "kind": kind, "evidence": evidence,
                  "candidate_labels": candidates, **record}
        trace.write(json_text(record) + "\n")
        trace.flush()
        records.append(record)
        for name, predicted in labels.items():
            annotations, directories = methods[name]
            judgments = {label: record["decisions"].get(label) for label in predicted}
            details.append({**dict(zip(KEY_FIELDS, key)), "kind": kind, "method": name,
                            "source_run": str(directories[key[0]]), "source_entry_present": key in annotations,
                            "raw_labels_json": json_text(raw[name]), "labels_json": json_text(predicted),
                            "judgments_json": json_text(judgments), "judge_status": record["status"],
                            "cache_key": record["cache_key"]})
    return details, records


def capacity_summary(records):
    profiles = [record["request_capacity"] for record in records if "request_capacity" in record]
    return {"max_candidates_per_column": max((len(record["candidate_labels"]) for record in records), default=0),
            "max_prompt_utf8_bytes": max((profile["prompt_utf8_bytes"] for profile in profiles), default=0),
            "max_output_token_cap": max((profile["output_token_cap"] or 0 for profile in profiles), default=0),
            "columns_with_increased_output_cap": sum(profile["output_cap_increased"] for profile in profiles),
            "columns_above_conservative_context_bound": sum(profile["context_capacity_risk"] for profile in profiles)}


def write_csv(path, rows, fields=None):
    rows = list(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output", required=True, help="New output directory, relative to the repo or absolute.")
    parser.add_argument("--offline", action="store_true", help="Align predictions and save evidence without running the judge.")
    parser.add_argument("--manual-review", help="Q6 review CSV directory. Overrides the config's manual_review entry.")
    args = parser.parse_args()
    started = monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    config_path = (ROOT / args.config).resolve()
    config_text = config_path.read_text(encoding="utf-8-sig")
    config = yaml.safe_load(config_text)
    sample = config["sampling"]
    if min(sample["sample_values"], sample["context_rows"]) < 0 or min(sample["max_context_columns"], sample["max_value_chars"]) < 1:
        raise ValueError("Invalid evidence sampling limits.")
    expected_inputs = {}
    scope, sources = load_scope(config["datasets"], sample, expected_inputs)
    experiments = {}
    methods, predictions, costs, historical_runs = load_methods(config["methods"], scope, experiments, expected_inputs)
    seed_keys = [(item["dataset"], item["setting_id"], item["seed"]) for item in experiments.values()
                 if item["seed"] is not None]
    if len(seed_keys) != len(set(seed_keys)):
        raise ValueError("Multiple runs for the same dataset, setting and sampling seed.")
    out = (ROOT / args.output).resolve()
    cache = (ROOT / config["cache_directory"]).resolve()
    if any(path.is_relative_to(run) for run in historical_runs for path in (out, cache)):
        raise ValueError("Q5 output and cache must stay outside historical run directories.")
    input_hashes = {str(path): fingerprint(path) for path in sorted(sources | predictions)}
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(config_text, encoding="utf-8")
    judge = None if args.offline else Judge(config["judge"], cache)
    with (out / "judge_records.jsonl").open("w", encoding="utf-8") as trace:
        details, records = judge_columns(scope, methods, judge, trace,
                                         config["judge"] if args.offline else None)
    write_csv(out / "column_evaluations.csv", details)
    metrics = list(metrics_summary(details, methods, experiments))
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "experiment_runs.csv", experiments.values())
    inventory_fields = ("label", "raw_spellings_json", "methods_json", "supported_columns",
                        "column_keys_json", "correct_assignments", "incorrect_assignments",
                        "unjudged_assignments", "same_support_labels_json")
    write_csv(out / "label_inventory.csv", label_inventory(details), inventory_fields)
    costs.extend(pooled_prediction_costs(costs, {key[0] for key in scope}))
    write_csv(out / "costs.csv", costs)
    manual_review = args.manual_review or config.get("manual_review")
    manual_summary = None
    manual_metrics = []
    if manual_review:
        review_dir = (ROOT / manual_review).resolve()
        manual_summary = evaluate_manual(review_dir, details, out, metric_records=manual_metrics)
        input_hashes.update({str(path): fingerprint(path) for path in sorted(review_dir.glob("q6_*.csv"))})
    manual_by_seed = [{**row, **experiments[row["method"], row["dataset"]]} for row in manual_metrics
                      if (row["method"], row["dataset"]) in experiments]
    write_csv(out / "seed_summary.csv", summarize_seeds(metrics, costs, manual_by_seed),
              ("dataset", "scope", "setting_id", *SETTING_FIELDS, "category", "metric", "n_seeds",
               "n_valid", "mean", "std", "comparison_note"))
    counts = Counter(record["status"] for record in records)
    summary = {
        "command": [sys.executable, *sys.argv], "working_directory": str(Path.cwd()),
        "python_version": sys.version.split()[0], "start_utc": started_at,
        "runtime_seconds": monotonic() - started, "source_config": str(config_path),
        "input_sha256": input_hashes, "offline": args.offline,
        "columns": len(scope), "experiment_runs": len(experiments), "manual_review": manual_summary,
        "candidate_columns": sum(bool(record["candidate_labels"]) for record in records),
        "candidate_pairs": sum(len(record["candidate_labels"]) for record in records),
        "judge_status_counts": dict(counts),
        "judge_request_capacity": capacity_summary(records),
        "judge_preflight_error": judge.preflight_error if judge else None,
        "shared_judge_cost": shared_cost(records),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(scope)} columns, {len(methods)} methods. Judge statuses: {dict(counts)}.")
    print(f"Judge request capacity: {summary['judge_request_capacity']}.")
    if summary["judge_preflight_error"]:
        print(summary["judge_preflight_error"])
    print(f"Shared judge: {summary['shared_judge_cost']}")
    print(f"Outputs: {out}")
    return int(not args.offline and any(status not in {"complete", "skipped"} for status in counts))


if __name__ == "__main__":
    raise SystemExit(main())
