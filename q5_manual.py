"""Score methods against column-scoped human judgments and gold types."""

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

KEY_FIELDS = ("dataset", "table", "column")
SCOPES = ("overall", "textual", "numerical")
REVIEW_FILES = (
    "q6_columns.csv", "q6_gold_labels.csv", "q6_aliases.csv", "q6_label_judgments.csv",
)
DETAIL_FIELDS = (*KEY_FIELDS, "kind", "method", "stratum", "gold_complete", "review_source",
                 "gold_labels_json", "human_verdicts_json", "llm_verdicts_json", "tp_labels_json",
                 "fp_labels_json", "fn_labels_json", "pending_labels_json", "unresolved_gold_json",
                 "annotated", "hit", "tp", "fp", "fn", "unjudged_predictions", "gold_labels",
                 "gold_resolved", "judged_pairs", "agreed_pairs")
METRIC_FIELDS = ("dataset", "method", "scope", "reviewed_columns", "gold_complete_columns",
                 "gold_resolved_columns", "annotated_columns", "gold_labels", "tp", "fp", "fn",
                 "unjudged_predictions", "manual_precision", "manual_recall", "manual_f1",
                 "hit_columns", "unknown_hit_columns", "manual_hit_rate", "judged_pairs", "agreed_pairs",
                 "human_llm_agreement")
PENDING_FIELDS = (*KEY_FIELDS, "kind", "stratum", "reason", "label", "methods_json",
                  "candidate_labels_json", "llm_verdict")
AGREEMENT_FIELDS = ("scope", "judged_pairs", "agreed_pairs", "human_llm_agreement",
                    "both_accept", "both_reject", "human_accept_llm_reject", "human_reject_llm_accept",
                    "missing_human_verdicts", "missing_llm_verdicts")


def normalize(label):
    return unicodedata.normalize("NFC", " ".join(label.split()).lower())


def column_key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(fields).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        return list(reader)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_review(directory):
    columns, gold_labels, aliases, judgments = (directory / name for name in REVIEW_FILES)
    reviews = {}
    for row in read_csv(columns, (*KEY_FIELDS, "stratum")):
        key = column_key(row)
        complete = (row.get("gold_complete") or "").strip().lower()
        if key in reviews or not all(key) or complete not in {"true", "false", ""}:
            raise ValueError(f"Invalid or duplicate Q6 column: {row}")
        reviews[key] = {"stratum": row["stratum"], "complete": complete == "true",
                        "source": row.get("source", ""), "gold": set(), "aliases": {}, "reject": set()}
    for row in read_csv(gold_labels, (*KEY_FIELDS, "gold_label")):
        key, label = column_key(row), normalize(row["gold_label"])
        if key not in reviews or label in {"", "none"}:
            raise ValueError(f"Invalid Q6 gold label: {row}")
        reviews[key]["gold"].add(label)
    for row in read_csv(aliases, (*KEY_FIELDS, "predicted_label", "gold_label")):
        key = column_key(row)
        label, gold = normalize(row["predicted_label"]), normalize(row["gold_label"])
        review = reviews.get(key)
        if not review or gold not in review["gold"] or label in {"", "none"}:
            raise ValueError(f"Invalid Q6 alias: {row}")
        if ((label in review["gold"] and label != gold)
                or review["aliases"].get(label, gold) != gold):
            raise ValueError(f"Conflicting Q6 alias: {row}")
        review["aliases"][label] = gold
    if judgments.is_file():
        for row in read_csv(judgments, (*KEY_FIELDS, "predicted_label", "human_verdict")):
            key, label = column_key(row), normalize(row["predicted_label"])
            review = reviews.get(key)
            if (not review or row["human_verdict"] != "reject" or label in {"", "none"}
                    or label in review["gold"] | review["aliases"].keys()):
                raise ValueError(f"Invalid or conflicting Q6 rejection: {row}")
            review["reject"].add(label)
    return reviews


def score_column(row, review):
    gold, aliases, rejected = (review[field] for field in ("gold", "aliases", "reject"))
    predictions = set(json.loads(row["labels_json"]))
    llm = json.loads(row["judgments_json"])
    matched = {label: aliases.get(label, label) for label in predictions
               if label in gold or label in aliases}
    tp, fp = set(matched.values()), predictions & rejected
    unresolved = predictions - matched.keys() - fp
    human = {label: True if label in matched else False if label in fp else None
             for label in sorted(predictions)}
    missing = gold - tp
    fn = missing if not unresolved else set()
    unresolved_gold = missing - fn
    paired = {label: verdict == llm.get(label) for label, verdict in human.items()
              if verdict is not None and llm.get(label) is not None}
    return {**{key: row[key] for key in (*KEY_FIELDS, "kind", "method")},
            "stratum": review["stratum"], "gold_complete": review["complete"],
            "review_source": review["source"], "gold_labels_json": json.dumps(sorted(gold)),
            "human_verdicts_json": json.dumps(human), "llm_verdicts_json": json.dumps(llm),
            "tp_labels_json": json.dumps(sorted(tp)), "fp_labels_json": json.dumps(sorted(fp)),
            "fn_labels_json": json.dumps(sorted(fn)), "pending_labels_json": json.dumps(sorted(unresolved)),
            "unresolved_gold_json": json.dumps(sorted(unresolved_gold)), "annotated": bool(predictions),
            "hit": True if tp else None if unresolved else False, "tp": len(tp), "fp": len(fp),
            "fn": len(fn), "unjudged_predictions": len(unresolved), "gold_labels": len(gold),
            "gold_resolved": review["complete"] and not unresolved_gold,
            "judged_pairs": len(paired), "agreed_pairs": sum(paired.values())}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def metric_rows(scores):
    by_method = defaultdict(lambda: defaultdict(list))
    for row in scores:
        by_method[row["method"]][row["dataset"]].append(row)
    for method, datasets in by_method.items():
        for dataset, rows in datasets.items():
            yield from scope_rows(dataset, method, rows)


def scope_rows(dataset, method, rows):
    for scope in SCOPES:
        subset = [row for row in rows if scope == "overall" or row["kind"] == scope]
        counts = {field: sum(row[field] for row in subset) for field in
                  ("tp", "fp", "fn", "unjudged_predictions", "gold_labels", "judged_pairs", "agreed_pairs")}
        tp, fp, fn = (counts[field] for field in ("tp", "fp", "fn"))
        hits = sum(row["hit"] is True for row in subset)
        unknown_hits = sum(row["hit"] is None for row in subset)
        gold_resolved = sum(row["gold_resolved"] for row in subset)
        recall_known = gold_resolved == len(subset)
        f1_known = recall_known and not counts["unjudged_predictions"]
        yield {"dataset": dataset, "method": method, "scope": scope, "reviewed_columns": len(subset),
               "gold_complete_columns": sum(row["gold_complete"] for row in subset),
               "gold_resolved_columns": gold_resolved,
               "annotated_columns": sum(row["annotated"] for row in subset), **counts,
               "manual_precision": rate(tp, tp + fp),
               "manual_recall": rate(tp, tp + fn) if recall_known else None,
               "manual_f1": rate(2 * tp, 2 * tp + fp + fn) if f1_known else None,
               "hit_columns": hits, "unknown_hit_columns": unknown_hits,
               "manual_hit_rate": rate(hits, len(subset)) if not unknown_hits else None,
               "human_llm_agreement": rate(counts["agreed_pairs"], counts["judged_pairs"])}


def agreement_rows(pair_votes):
    if not pair_votes:
        return
    for scope in SCOPES:
        votes = Counter((human, judge) for kind, human, judge in pair_votes.values()
                        if scope == "overall" or scope == kind)
        both_accept, both_reject = votes[True, True], votes[False, False]
        false_reject, false_accept = votes[True, False], votes[False, True]
        paired = both_accept + both_reject + false_reject + false_accept
        agreed = both_accept + both_reject
        yield {"scope": scope, "judged_pairs": paired, "agreed_pairs": agreed,
               "human_llm_agreement": rate(agreed, paired), "both_accept": both_accept,
               "both_reject": both_reject, "human_accept_llm_reject": false_reject,
               "human_reject_llm_accept": false_accept,
               "missing_human_verdicts": sum(n for (human, _), n in votes.items() if human is None),
               "missing_llm_verdicts": sum(n for (_, judge), n in votes.items() if judge is None)}


def evaluate_manual(review_dir: Path, detail_rows: list[dict], output_dir: Path,
                    metric_records: list | None = None) -> dict:
    reviews = read_review(review_dir)
    review_datasets = {key[0] for key in reviews}
    target_columns = {column_key(row) for row in detail_rows}
    target_datasets = {key[0] for key in target_columns}
    scores, pending, pair_votes = [], {}, {}
    for row in detail_rows:
        key = column_key(row)
        if key[0] not in review_datasets:
            continue
        review = reviews.get(key)
        predicted = json.loads(row["labels_json"])
        judge = json.loads(row["judgments_json"])
        if review:
            score = score_column(row, review)
            scores.append(score)
            human = json.loads(score["human_verdicts_json"])
            for label in predicted:
                vote = (row["kind"], human[label], judge.get(label))
                if pair_votes.setdefault((*key, label), vote) != vote:
                    raise ValueError(f"Conflicting shared Q5 verdict for {key} / {label}")
            missing = [("unreviewed_label", label) for label, verdict in human.items() if verdict is None]
            if not review["complete"]:
                missing.append(("incomplete_gold", ""))
        else:
            missing = [("unreviewed_column", "")]
        for reason, label in missing:
            entry = pending.setdefault((*key, reason, label), {**dict(zip(KEY_FIELDS, key)),
                                       "kind": row["kind"], "reason": reason, "label": label,
                                       "stratum": review["stratum"] if review else "",
                                       "methods_json": set(), "candidate_labels_json": set(),
                                       "llm_verdict": judge.get(label)})
            entry["methods_json"].add(row["method"])
            entry["candidate_labels_json"].update([label] if label else predicted)

    pending_rows = [{**row, **{field: json.dumps(sorted(row[field]))
                              for field in ("methods_json", "candidate_labels_json")}}
                    for row in pending.values()]
    agreement = list(agreement_rows(pair_votes))
    metrics = list(metric_rows(scores))
    if metric_records is not None:
        metric_records.extend(metrics)
    write_csv(output_dir / "manual_metrics.csv", METRIC_FIELDS, metrics)
    write_csv(output_dir / "manual_column_details.csv", DETAIL_FIELDS, scores)
    write_csv(output_dir / "manual_pending.csv", PENDING_FIELDS, pending_rows)
    write_csv(output_dir / "manual_agreement.csv", AGREEMENT_FIELDS, agreement)
    return {"review_directory": str(review_dir), "reviewed_input_columns": len(reviews),
            "review_input_datasets": sorted(review_datasets),
            "datasets_without_human_review": sorted(target_datasets - review_datasets),
            "unreviewed_target_columns_by_dataset": dict(sorted(Counter(
                key[0] for key in target_columns if key not in reviews).items())),
            "reviewed_target_columns": len({column_key(row) for row in scores}),
            "reviewed_method_column_rows": len(scores), "pending_items": len(pending_rows),
            "pending_reasons": dict(Counter(row["reason"] for row in pending_rows)),
            "agreement": agreement[0] if agreement else None}
