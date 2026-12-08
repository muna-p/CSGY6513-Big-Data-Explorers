"""Recompute paper results from the archived predictions and judge decisions."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import sys

from q5_experiments import COST_METRICS, SETTING_FIELDS, summarize_seeds
from q5_manual import read_review
from q5_metrics import label_inventory, metrics_summary, pooled_prediction_costs, shared_cost
from report_support.manual_table import aggregate, judge_pairs, score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KEY_FIELDS = ("dataset", "table", "column")
QUALITY = ("column_coverage", "annotation_precision_micro", "hit_rate",
           "hit_rate_annotated", "predicted_types")
POOLS = ("main", "controlled_reference", "tail", "numerical", "pilot")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(path, records):
    records = list(records)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def exact(actual, expected, location):
    if actual != expected:
        raise ValueError(f"{location}: {actual!r} differs from {expected!r}")


def check_value(value, archived, location):
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if not archived or not isclose(value, float(archived), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{location}: {value} differs from {archived!r}")
    else:
        exact("" if value is None else str(value), archived, location)


def prediction_digest(predictions):
    keys = ("method", *KEY_FIELDS)
    records = sorted(predictions, key=lambda row: tuple(row[k] for k in keys))
    return sha256(json.dumps(records, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def archive(pool, main_predictions=()):
    directory = RESULTS / pool
    path = directory / "predictions.csv"
    predictions = rows(path) if path.exists() else []
    selection = directory / "reused_predictions.json"
    if selection.exists():
        proof = read_json(selection)
        methods = set(proof["methods"])
        reused = [{k:v for k,v in r.items() if k!="judgments_json"}
                  for r in main_predictions if r["method"] in methods]
        exact(len(reused), proof["rows"], (pool, "reused prediction count"))
        exact(prediction_digest(reused), proof["sha256"], (pool, "reused prediction identity"))
        predictions += reused
    with (directory / "verdicts.jsonl").open(encoding="utf-8") as handle:
        verdicts = {key(row): row for line in handle for row in [json.loads(line)]}
    observed = defaultdict(set)
    methods = defaultdict(set)
    for row in predictions:
        col = key(row)
        methods[row["method"], row["dataset"]].add(col)
        selected = json.loads(row["labels_json"])
        decisions = verdicts[col]["decisions"]
        exact(row["kind"], verdicts[col]["kind"], col)
        observed[col].update(selected)
        row["judgments_json"] = json.dumps({label: decisions.get(label) for label in selected})
    for col, verdict in verdicts.items():
        exact(observed[col], set(verdict["candidate_labels"]), (pool, col, "candidate union"))
    for (_, dataset), seen in methods.items():
        exact(seen, {col for col in verdicts if col[0] == dataset}, (pool, dataset, "column universe"))
    runs_file = directory / "runs.csv"
    runs = rows(runs_file) if runs_file.is_file() else []
    experiments = {(r["method"], r["dataset"]): r for r in runs}
    metrics = list(metrics_summary(predictions, sorted({r["method"] for r in predictions}), experiments or None))
    reference = rows(directory / "reference_metrics.csv")
    identity = lambda r: (r["method"], r.get("dataset", "NYC-E"), r["scope"])
    expected = {identity(r): r for r in reference}
    exact(len(metrics), len(expected), (pool, "metric rows"))
    for row in metrics:
        for field, value in row.items():
            if field in expected[identity(row)]:
                check_value(value, expected[identity(row)][field], (pool, identity(row), field))
    costs = rows(directory / "costs.csv")
    for row in costs:
        for field in COST_METRICS:
            value = row.get(field)
            row[field] = float(value) if value else None
        row["seed"] = row["seed"] or None
        row["embedding_cache_status"] = row["embedding_cache_status"] or None
        row.update({k: v for k, v in experiments.get((row["method"], row["dataset"]), {}).items() if k in SETTING_FIELDS})
    individual = [r for r in costs if r["dataset"] != "ALL"]
    pooled = list(pooled_prediction_costs(individual, {c[0] for c in verdicts}))
    recorded = {(r["method"], r["phase"], r["setting_id"], r["seed"]):r for r in costs if r["dataset"] == "ALL"}
    for row in pooled:
        old = recorded[row["method"],row["phase"],row["setting_id"],row["seed"]]
        for field in COST_METRICS:
            if row[field] is not None:
                check_value(row[field], str(old[field]) if old[field] is not None else "", (pool, "pooled cost", field))
    return predictions, verdicts, metrics, individual + pooled


def summaries(metrics, costs):
    groups = defaultdict(list)
    prediction_cost = {(r["method"], r["dataset"]):r for r in costs if r["phase"] == "prediction_pipeline"}
    for row in metrics:
        sampler = "native_cascade" if row["comparison"] == "baseline" else row["sampling_method"]
        groups[row["dataset"], sampler, row["sampling_budget"], row["scope"]].append(row)
    for (dataset, sampler, budget, scope), group in sorted(groups.items()):
        result = dict(dataset=dataset,sampler=sampler,budget=budget,scope=scope,n_observed=len(group))
        cost_group = [prediction_cost[r["method"],dataset] for r in group] if scope == "overall" else []
        for records, fields in ((group, QUALITY), (cost_group, COST_METRICS[:5])):
            for field in fields:
                values = [r[field] for r in records if r[field] is not None]
                result[field+"_mean"] = mean(values) if values else None
                result[field+"_std"] = stdev(values) if len(values)>1 else None
        yield result


def tail_tables(metrics, out):
    matched = defaultdict(dict)
    for r in metrics:
        matched[r["dataset"],r["scope"],r["seed"]][r["sampling_method"]] = r
    pairs = []
    for (dataset, scope, seed), methods in sorted(matched.items()):
        before, after = (methods[k] for k in ("character_pattern","character_pattern_tail"))
        for metric in QUALITY[:3]:
            control, treatment = before[metric],after[metric]
            pairs.append(dict(dataset=dataset, scope=scope, seed=seed, metric=metric, control=control,
                              treatment=treatment, delta=treatment-control if None not in (control,treatment) else None,
                              target_columns=before["total_columns"]))
    groups = defaultdict(list)
    for r in pairs:
        if r["delta"] is not None:
            groups[r["dataset"],r["scope"],r["metric"]].append(r["delta"])
    summary = [dict(dataset=d,scope=s,metric=m,n_valid_seeds=len(v),mean_paired_delta=mean(v),
                    sample_sd_delta=stdev(v) if len(v)>1 else None) for (d,s,m),v in groups.items()]
    save(out/"tail_quality_pairs.csv",pairs)
    save(out/"tail_quality_summary.csv",summary)
    return {r["dataset"]:r["mean_paired_delta"]*100 for r in summary if r["scope"]=="textual" and r["metric"]=="hit_rate"}


def write_tail_costs(costs, out):
    paired = defaultdict(dict)
    for r in costs:
        if r["phase"] in ("prediction_pipeline", "ctd", "ccta"):
            paired[r["dataset"],r["phase"],r["seed"]][r["sampling_method"]] = r
    result=[]
    for (dataset, phase, seed), methods in sorted(paired.items()):
        before,after=(methods[m] for m in ("character_pattern","character_pattern_tail"))
        for field in COST_METRICS[:5]:
            a,b=before[field],after[field]
            result.append(dict(dataset=dataset,phase=phase,seed=seed,metric=field,control=a,treatment=b,
                               delta=b-a if None not in (a,b) else None))
    save(out/"tail_cost_pairs.csv",result)


def manual_tables(out, pilot):
    review = read_review(ROOT/"q6_review")
    pilot_index={(r["method"],key(r)):r for r in pilot}
    details=[]
    for r in rows(RESULTS/"manual/predictions.csv"):
        column=key(r)
        raw=json.loads(r["raw_predictions_json"])
        votes=json.loads(r["llm_verdicts_json"])
        if r["cohort"]=="final_shared_pilot":
            archived=pilot_index["length" if r["method"]=="length" else "character_pattern_b10_s42",column]
            exact(votes,json.loads(archived["judgments_json"]),column)
        details.append(score(r["cohort"],r["method"],column,review[column],raw,votes,"",""))
    result=aggregate(details)
    references={(r["cohort"],r["method"]):r for r in rows(RESULTS/"manual/reference_metrics.csv")}
    for row in result:
        expected=references[row["cohort"],row["method"]]
        for k,v in row.items():
            check_value(v,expected[k],("manual",row["cohort"],row["method"],k))
    save(out/"manual_column_details.csv",details)
    final=[{k:v for k,v in r.items() if k!="f1"} for r in result if r["cohort"]=="final_shared_pilot"]
    pairs=[r for r in judge_pairs(details) if r["cohort"]=="final_shared_pilot"]
    save(out/"manual_table.csv",final)
    save(out/"manual_judge_pairs.csv",pairs)
    return {"columns":len(review),"pending":{r["method"]:r["pending_predictions"] for r in final},
            "agreement":[sum(r["agreement"] for r in pairs),len(pairs)]}


def numerical_table(numerical, out):
    by_variant={(m["method"],m["scope"]):m for m in numerical}
    history=rows(RESULTS/"numerical/historical_clustering.csv")
    table=[]
    for source in history:
        method="q4_"+source["variant"]
        n=by_variant[method,"numerical"]
        o=by_variant[method,"overall"]
        for field, val in [("covered_numerical_columns",n["annotated_columns"]),("covered_columns",o["annotated_columns"])]:
            check_value(val,source[field],(method,field))
        table.append(dict(variant=source["variant"], value_threshold=source["value_threshold"],
                          numeric_value_communities=source["numeric_value_communities"],
                          numeric_combined_clusters=source["numeric_combined_clusters"],
                          covered_numeric=n["annotated_columns"],numeric_columns=n["total_columns"],
                          shared_numeric_accepted=n["correct_assignments"],shared_numeric_predicted=n["predicted_assignments"],
                          legacy_numeric_accepted=source["numeric_legacy_correct_pairs"],
                          legacy_numeric_judged=source["numeric_legacy_judged_pairs"],
                          covered_all=o["annotated_columns"],all_columns=o["total_columns"],
                          shared_all_accepted=o["correct_assignments"],shared_all_judged=o["correct_assignments"]+o["incorrect_assignments"]))
    save(out/"numerical_table.csv",table)
    return next(r for r in table if r["variant"]=="magnitude_t75")


def sensitivity(main, old, pred_main, pred_old, out):
    prediction_key=lambda r:(r["method"],key(r))
    old_labels={prediction_key(r):(r["raw_labels_json"],r["labels_json"]) for r in pred_old}
    exact(old_labels,{prediction_key(r):(r["raw_labels_json"],r["labels_json"]) for r in pred_main
                      if r["method"]!="original_stratyper_baseline"},"controlled predictions across evaluation pools")
    comparable=0
    changed=[]
    for col, record in old.items():
        exact(record["evidence_sha256"],main[col]["evidence_sha256"],("shared evidence",col))
        for label, verdict in record["decisions"].items():
            later=main[col]["decisions"][label]
            comparable+=1
            if verdict!=later:
                changed.append(dict(zip(KEY_FIELDS,col),label=label,old=verdict,final=later))
    save(out/"judge_verdict_changes.csv",changed)
    return {"changed":len(changed),"comparable":comparable,"columns":len({key(r) for r in changed}),
            "changed_candidate_pools":sum(set(r["candidate_labels"])!=set(main[c]["candidate_labels"]) for c,r in old.items())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("artifacts/offline"),help="New destination for regenerated outputs.")
    parser.add_argument("--no-figures",action="store_true",help="Run table and metric checks with only the standard library.")
    args=parser.parse_args()
    out=args.output.resolve()
    if out.is_relative_to(RESULTS) or out.exists():
        parser.error("Choose a new output directory outside results/.")
    out.mkdir(parents=True)
    for relative,item in read_json(RESULTS/"provenance.json").items():
        exact(sha256((ROOT/relative).read_bytes()).hexdigest(),item["export_sha256"],relative)
    replay={"main":archive("main")}
    for pool in POOLS[1:]:
        replay[pool]=archive(pool,replay["main"][0])
    for pool,(pred,_,metrics,costs) in replay.items():
        save(out/f"{pool}_metrics.csv",metrics)
        if all("setting_id" in row for row in metrics):
            save(out/f"{pool}_seed_summary.csv",summarize_seeds(
                [dict(row, seed=row["seed"] or None) for row in metrics],
                [r for r in costs if r["setting_id"] and all(k in r for k in SETTING_FIELDS)]))
    pred,judge,metrics,costs=replay["main"]
    summary=list(summaries(metrics,costs))
    save(out/"main_scope_summary.csv",summary)
    main_overall=[m for m in summary if m["dataset"]=="ALL" and m["scope"]=="overall"]
    save(out/"main_table.csv",main_overall)
    native=next(r for r in metrics if (r["dataset"],r["scope"],r["comparison"])==("ALL","overall","baseline"))
    native_cost=next(r for r in costs if (r["dataset"],r["phase"],r["method"])==("ALL","prediction_pipeline",native["method"]))
    get=lambda sampler,budget: next(r for r in main_overall if r["sampler"]==sampler and r["budget"]==str(budget))
    manifests=[read_json(ROOT/"data/manifests"/f"{dataset}_subset-20.json") for dataset in ("NYC-E","NYC-CG")]
    totals={field:sum(table[field] for m in manifests for table in m["tables"]) for field in
            ("rows","columns","textual_columns","numerical_columns","other_columns")}
    totals["tables"]=sum(len(m["tables"]) for m in manifests)
    exact(Counter(r["kind"] for r in judge.values()),
          Counter({k:totals[k+"_columns"] for k in ("textual","numerical","other")}),"manifest versus evaluation pool")
    exact(len(judge),totals["columns"],"manifest column count")
    inventory=list(label_inventory(pred))
    save(out/"main_label_inventory.csv",inventory)
    controlled_cov=[r["column_coverage_mean"] for r in main_overall if r["sampler"]!="native_cascade"]
    tails=rows(RESULTS/"tail/prompt_pairs.csv")
    native_text=[r for r in rows(RESULTS/"main/native_sampling.csv") if r["kinds"]=="textual"]
    prompt_stats=defaultdict(Counter)
    for row in rows(RESULTS/"main/sampling_prompts.csv"):
        counts=prompt_stats[row["budget"]]
        counts["prompts"]+=1
        counts["selected"]+=int(row["actual_sample_count"])
        counts["slots"]+=int(row["budget"])
    write_tail_costs(replay["tail"][3],out)
    checks=dict(main_scope=totals,
                main_runs=len({(r["method"],r["dataset"]) for r in pred}),
                candidate_columns=sum(bool(r["candidate_labels"]) for r in judge.values()),
                candidate_pairs=sum(len(r["candidate_labels"]) for r in judge.values()),
                native={"coverage":[native["annotated_columns"],native["total_columns"]],
                        "precision":[native["correct_assignments"],native["predicted_assignments"]],
                        "hit":[native["hit_columns"],native["total_columns"]],
                        "tokens":native_cost["total_tokens"],"calls":native_cost["llm_calls"],
                        "textual_prompts":len(native_text),
                        "textual_prompts_over_budget":sum(int(r["sample_count"])>int(r["nominal_budget"]) for r in native_text),
                        "max_textual_samples":max(int(r["sample_count"]) for r in native_text)},
                controlled={"random_b5_precision_pct":get("random",5)["annotation_precision_micro_mean"]*100,
                            "character_b5_precision_pct":get("character_pattern",5)["annotation_precision_micro_mean"]*100,
                            "length_b10_tokens":get("length",10)["total_tokens_mean"],
                            "coverage_spread_pp":(max(controlled_cov)-min(controlled_cov))*100,
                            "prompt_budget_counts":prompt_stats},
                tail={"runs":len({(r["method"],r["dataset"]) for r in replay["tail"][0]}),
                      "prompt_pairs":len(tails),"triggered":sum(r["quota_triggered"]=="True" for r in tails),
                      "textual_hit_delta_pp":tail_tables(replay["tail"][2],out)},
                numerical=numerical_table(replay["numerical"][2],out),
                manual=manual_tables(out,replay["pilot"][0]),
                redundancy={"normalized":len(inventory),"spelling_normalized":len({re.sub(r"[^0-9a-z]","",r["label"].lower()) for r in inventory})},
                sensitivity=sensitivity(judge,replay["controlled_reference"][1],pred,replay["controlled_reference"][0],out),
                judge_costs={pool:shared_cost(list(replay[pool][1].values())) for pool in POOLS})
    (out/"checks.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(checks,indent=2))
    support=ROOT/"report_support"
    subprocess.run([sys.executable,str(support/"make_table_rows.py"),str(out/"main_scope_summary.csv"),str(out)],check=True)
    if not args.no_figures:
        for script,source,name in (
            ("plot_textual_by_dataset.py",out/"main_scope_summary.csv","textual_by_dataset_budget"),
            ("plot_tail_column.py",out,"tail_textual_paired_deltas_column"),
            ("plot_numerical.py",RESULTS/"numerical/pair_similarities.csv","q4_matched_pair_cosine"),
        ):
            subprocess.run([sys.executable,str(support/script),str(source),str(out/f"{name}.pdf")],check=True)


if __name__=="__main__":
    main()

