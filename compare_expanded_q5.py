"""Audit the effect of adding the native cascade to the fixed subset-20 Q5."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path


COLUMN = ("dataset", "table", "column")
METRICS = ("column_coverage", "annotation_precision_micro", "hit_rate", "hit_rate_annotated",
           "correct_assignments", "incorrect_assignments", "hit_columns")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate Q5 records on {fields}")
    return result


def compare_judgments(before, after):
    records = [index([json.loads(line) for line in
                      (p / "judge_records.jsonl").read_text(encoding="utf-8").splitlines()], COLUMN)
               for p in (before, after)]
    if records[0].keys() != records[1].keys():
        raise ValueError("Judged column inventory changed")
    counts, columns = Counter(), []
    for key, old in records[0].items():
        new = records[1][key]
        if new["evidence"] != old["evidence"]:
            raise ValueError(f"Evidence changed: {key}")
        old_labels, new_labels = set(old["candidate_labels"]), set(new["candidate_labels"])
        if not old_labels <= new_labels:
            raise ValueError(f"Original candidates disappeared: {key}")
        added = new_labels - old_labels
        changed = {label: [old["decisions"][label], new["decisions"][label]]
                   for label in sorted(old_labels) if old["decisions"][label] != new["decisions"][label]}
        if added:
            if new["cache_hit"]:
                raise ValueError(f"A changed candidate union reused a cache entry: {key}")
            counts["columns_with_added_candidates"] += 1
            counts["added_candidate_pairs"] += len(added)
            counts["columns_judged_for_first_time"] += not old_labels
        elif old_labels:
            counts["unchanged_candidate_columns"] += 1
            counts["unchanged_candidate_cache_hits"] += new["cache_hit"]
            if old["cache_key"] != new["cache_key"] or changed:
                raise ValueError(f"Unchanged candidate union has a different key or verdict: {key}")
        else:
            counts["columns_without_candidates"] += 1
        if changed:
            counts["columns_with_changed_old_verdicts"] += 1
            counts["old_label_verdict_flips"] += len(changed)
            counts["old_label_accepted_to_rejected"] += sum(a and not b for a, b in changed.values())
            counts["old_label_rejected_to_accepted"] += sum(not a and b for a, b in changed.values())
        if added or changed:
            columns.append({**dict(zip(COLUMN, key)), "before_candidates": len(old_labels),
                            "after_candidates": len(new_labels), "added_labels_json": json.dumps(sorted(added)),
                            "flipped_old_labels_json": json.dumps(changed)})
    return dict(counts), columns


def compare_metrics(before, after):
    keys = ("dataset", "scope", "method")
    old = index(read_csv(before / "metrics.csv"), keys)
    new = index([row for row in read_csv(after / "metrics.csv") if row["comparison"] != "baseline"], keys)
    if old.keys() != new.keys():
        raise ValueError("Controlled metric row inventory changed")
    rows = []
    for key, previous in old.items():
        current = new[key]
        invariant = ("total_columns", "annotated_columns", "predicted_assignments", "column_coverage",
                     "predicted_types", "singleton_predicted_types", "assignments_per_predicted_type")
        if any(previous[field] != current[field] for field in invariant):
            raise ValueError(f"Controlled prediction statistics changed: {key}")
        result = {field: previous[field] for field in (*keys, "sampling_method", "sampling_budget", "seed")}
        for field in METRICS:
            a, b = previous[field], current[field]
            result[f"{field}_before"] = a
            result[f"{field}_after"] = b
            result[f"{field}_delta"] = float(b) - float(a) if a and b else None
        rows.append(result)
    return rows


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    old, new = [read_json(p / "run_summary.json") for p in (args.before, args.after)]
    if any(j["offline"] or j["columns"] != 353 or j["experiment_runs"] != runs
           or j["judge_status_counts"].get("complete") != j["candidate_columns"]
           for j, runs in [(old, 54), (new, 56)]):
        raise ValueError("Expected complete online Q5 results for the 54- and 56-run subset-20 grids")
    hashes = old["input_sha256"]
    if any(new["input_sha256"].get(path) != digest for path, digest in hashes.items()):
        raise ValueError("A prior data or prediction file changed")
    details = [index([row for row in read_csv(p / "column_evaluations.csv")
                      if row["method"] != "original_stratyper_baseline"], (*COLUMN, "method"))
               for p in (args.before, args.after)]
    if details[0].keys() != details[1].keys() or any(
        any(row[field] != details[1][key][field] for field in ("source_entry_present", "raw_labels_json", "labels_json"))
        for key, row in details[0].items()
    ):
        raise ValueError("Controlled per-column predictions changed")
    counts, changed = compare_judgments(args.before, args.after)
    metrics = compare_metrics(args.before, args.after)
    summary = dict(common_input_hashes=len(hashes), checked_controlled_predictions=len(details[0]),
                   controlled_metric_rows=len(metrics), **counts)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "changed_judge_columns.csv", changed, (*COLUMN, "before_candidates", "after_candidates",
              "added_labels_json", "flipped_old_labels_json"))
    write_csv(args.output / "controlled_metrics_before_after.csv", metrics, list(metrics[0]))
    (args.output / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
