"""Historical human scoring and recall bounds from the pilot audit."""
import json
from collections import defaultdict
from q5_manual import normalize

KEYS = ("dataset", "table", "column")

def json_cell(values):
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


def normalized_set(values):
    return {normalize(value) for value in values} - {"", "none"}


def score(run, method, key, review, raw, judge, source, judge_source, source_line=None):
    gold, aliases, rejected = (review[field] for field in ("gold", "aliases", "reject"))
    labels = normalized_set(raw)
    accepted = {label: aliases.get(label, label) for label in labels & (gold | aliases.keys())}
    tp, fp = set(accepted.values()), labels & rejected
    pending = labels - accepted.keys() - fp
    missing = gold - tp
    verdicts = {label: True if label in accepted else False if label in fp else None for label in sorted(labels)}
    assert not set(judge) - labels
    return {**dict(zip(KEYS, key)), "cohort": run, "method": method, "stratum": review["stratum"],
            "gold_labels_json": json_cell(sorted(gold)), "gold_complete": review["complete"],
            "raw_predictions_json": json_cell(raw), "accepted_to_gold_json": json_cell(accepted),
            "confirmed_fp_json": json_cell(sorted(fp)), "pending_labels_json": json_cell(sorted(pending)),
            "confirmed_fn_json": json_cell(sorted(missing) if not pending else []),
            "unresolved_gold_json": json_cell(sorted(missing) if pending else []),
            "human_verdicts_json": json_cell(verdicts), "llm_verdicts_json": json_cell(judge),
            "tp": len(tp), "fp": len(fp), "fn": len(missing) if not pending else 0,
            "unresolved_gold": len(missing) if pending else 0,
            "pending_predictions": len(pending), "annotated": bool(labels), "confirmed_hit": bool(tp),
            "unresolved_hit": bool(pending and not tp), "prediction_source": source,
            "judge_source": judge_source, "judge_source_line": source_line}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def judge_pairs(rows):
    groups = {}
    for row in rows:
        for label, llm in json.loads(row["llm_verdicts_json"]).items():
            human = json.loads(row["human_verdicts_json"])[label]
            if human is None or llm is None:
                continue
            key = tuple(row[field] for field in ("cohort", *KEYS)) + (label,)
            pair = groups.setdefault(key, {"cohort": row["cohort"], **{k: row[k] for k in KEYS},
                                           "label": label, "human_correct": human, "llm_correct": llm,
                                           "agreement": human == llm, "methods": [],
                                           "judge_source": row["judge_source"],
                                           "judge_source_line": row["judge_source_line"]})
            assert pair["human_correct"] == human and pair["llm_correct"] == llm
            pair["methods"].append(row["method"])
    return [dict(pair, methods=" | ".join(sorted(pair["methods"]))) for pair in groups.values()]


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["method"]].append(row)
    metrics = []
    for (cohort, method), group in groups.items():
        assert len(group) == 8
        counts = {field: sum(row[field] for row in group)
                  for field in ("tp", "fp", "fn", "unresolved_gold", "pending_predictions", "annotated", "confirmed_hit", "unresolved_hit")}
        tp, fp, fn, unresolved, pending, annotated, hits, unresolved_hits = counts.values()
        total_gold = sum(len(json.loads(row["gold_labels_json"])) for row in group)
        complete = all(row["gold_complete"] for row in group)
        assert tp + fn + unresolved == total_gold
        pairs = judge_pairs(group)
        agrees = sum(pair["agreement"] for pair in pairs)
        metrics.append({"cohort": cohort, "method": method, "reviewed_columns": len(group),
                        "gold_concepts": total_gold, **counts,
                        "precision_adjudicated_numerator": tp, "precision_adjudicated_denominator": tp + fp,
                        "precision_adjudicated": ratio(tp, tp + fp),
                        "recall": ratio(tp, total_gold) if complete and not unresolved else None,
                        "f1": ratio(2 * tp, 2 * tp + fp + fn) if complete and not pending else None,
                        "hit_rate": ratio(hits, len(group)) if not unresolved_hits else None,
                        "recall_lower_bound": ratio(tp, total_gold) if complete else None,
                        "recall_upper_bound": ratio(tp + unresolved, total_gold) if complete else None,
                        "hit_rate_lower_bound": ratio(hits, len(group)),
                        "hit_rate_upper_bound": ratio(hits + unresolved_hits, len(group)),
                        "agreement_numerator": agrees, "agreement_denominator": len(pairs),
                        "human_llm_agreement": ratio(agrees, len(pairs))})
    return metrics


