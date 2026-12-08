"""Metric calculations shared by live evaluation and saved-record replay."""
from collections import Counter, defaultdict
import json

from q5_experiments import COST_METRICS, SETTING_FIELDS
from q5_manual import normalize as label_key

KEY_FIELDS = ("dataset", "table", "column")

def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics_summary(details, methods, experiments=None):
    groups = defaultdict(list)
    all_datasets = {row["dataset"] for row in details}
    for row in details:
        groups[row["method"], row["dataset"]].append(row)
    for name in methods:
        datasets = sorted(dataset for method, dataset in groups if method == name)
        method_groups = [(dataset, groups[name, dataset]) for dataset in datasets]
        if experiments and len(datasets) > 1 and set(datasets) == all_datasets:
            identities = {(experiments[name, dataset]["setting_id"], experiments[name, dataset]["seed"])
                          for dataset in datasets}
            if len(identities) == 1:
                method_groups.append(("ALL", [row for _, rows in method_groups for row in rows]))
        for dataset, rows in method_groups:
            metadata = {"dataset": dataset}
            if experiments is not None:
                settings = experiments[name, datasets[0] if dataset == "ALL" else dataset]
                metadata.update({key: settings[key] for key in (*SETTING_FIELDS, "seed", "setting_id")})
            yield from scope_metrics(name, rows, metadata)


def scope_metrics(name, rows, metadata):
    scopes = ("overall", "textual", "numerical")
    if any(row["kind"] == "other" for row in rows):
        scopes += ("other",)
    for scope in scopes:
        selected = [row for row in rows if scope == "overall" or row["kind"] == scope]
        outcomes = [json.loads(row["judgments_json"]) for row in selected]
        support = Counter(label for labels in outcomes for label in labels)
        decisions = Counter(verdict for labels in outcomes for verdict in labels.values())
        annotated = sum(map(bool, outcomes))
        hits = sum(True in labels.values() for labels in outcomes)
        unknown = sum(True not in labels.values() and None in labels.values() for labels in outcomes)
        correct, incorrect, unjudged = (decisions[v] for v in (True, False, None))
        yield {
            "method": name, **metadata, "scope": scope, "total_columns": len(selected),
            "annotated_columns": annotated, "predicted_assignments": sum(support.values()),
            "correct_assignments": correct, "incorrect_assignments": incorrect,
            "unjudged_assignments": unjudged, "hit_columns": hits, "unknown_hit_columns": unknown,
            "column_coverage": ratio(annotated, len(selected)),
            "annotation_precision_micro": ratio(correct, correct + incorrect),
            "hit_rate": None if unknown else ratio(hits, len(selected)),
            "hit_rate_annotated": None if unknown else ratio(hits, annotated),
            "predicted_types": len(support), "singleton_predicted_types": sum(n == 1 for n in support.values()),
            "assignments_per_predicted_type": ratio(sum(support.values()), len(support)),
        }


def label_inventory(details):
    inventory = defaultdict(lambda: {"methods": set(), "spellings": set(), "columns": set(), "votes": Counter()})
    for row in details:
        raw = json.loads(row["raw_labels_json"])
        spellings = [raw] if isinstance(raw, str) else (raw or [])
        key = tuple(row[field] for field in KEY_FIELDS)
        for label, verdict in json.loads(row["judgments_json"]).items():
            item = inventory[label]
            item["columns"].add(key)
            item["methods"].add(row["method"])
            item["spellings"].update(value for value in spellings if isinstance(value, str) and label_key(value) == label)
            item["votes"][verdict] += 1
    support_groups = defaultdict(list)
    for label, item in inventory.items():
        support_groups[frozenset(item["columns"])].append(label)
    for label, item in sorted(inventory.items()):
        yield {"label": label, "raw_spellings_json": json_text(sorted(item["spellings"])),
               "methods_json": json_text(sorted(item["methods"])), "supported_columns": len(item["columns"]),
               "column_keys_json": json_text(sorted(item["columns"])),
               "correct_assignments": item["votes"][True], "incorrect_assignments": item["votes"][False],
               "unjudged_assignments": item["votes"][None],
               "same_support_labels_json": json_text(sorted(set(support_groups[frozenset(item["columns"])]) - {label}))}


def shared_cost(records):
    calls = [record for record in records if record["called"]]
    result = {"http_attempts": len(calls), "llm_calls": sum(record.get("model_responded", False) for record in calls),
              "cache_hits": sum(record["cache_hit"] for record in records)}
    for field in ("wall_seconds", "input_tokens", "output_tokens"):
        values = [record.get(field) for record in calls]
        result[field] = sum(values) if all(value is not None for value in values) else None
        result[f"{field}_observed_calls"] = sum(value is not None for value in values)
    result["total_tokens"] = (result["input_tokens"] + result["output_tokens"]
                              if result["input_tokens"] is not None and result["output_tokens"] is not None else None)
    for key, field in (("load_duration", "model_load_seconds"), ("total_duration", "server_seconds")):
        values = [record["response"].get(key) if isinstance(record.get("response"), dict) else None
                  for record in calls]
        result[field] = sum(values) / 1e9 if all(value is not None for value in values) else None
        result[f"{field}_observed_calls"] = sum(value is not None for value in values)
    return result


def pooled_prediction_costs(costs, datasets):
    """Sum matching dataset costs within each seed to match the pooled quality rows."""
    groups = defaultdict(list)
    for row in costs:
        groups[row["method"], row["phase"], row["setting_id"], row["seed"]].append(row)
    if len(datasets) < 2:
        return
    for (method, phase, setting_id, seed), group in groups.items():
        if len(group) != len(datasets) or {row["dataset"] for row in group} != datasets:
            continue
        pooled = {"dataset": "ALL", "method": method, "phase": phase, "setting_id": setting_id, "seed": seed,
                  "cost_scope": "sum_of_dataset_runs", **{field: group[0][field] for field in SETTING_FIELDS}}
        states = {row.get("embedding_cache_status") for row in group}
        pooled["embedding_cache_status"] = next(iter(states)) if len(states) == 1 else None
        for metric in COST_METRICS:
            values = [row.get(metric) for row in group]
            pooled[metric] = sum(values) if all(value is not None for value in values) else None
        yield pooled


