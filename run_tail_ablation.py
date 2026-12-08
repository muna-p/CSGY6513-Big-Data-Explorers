"""Compare B10 cluster sampling with and without a lower-ranked pattern quota."""

import argparse
from collections import Counter
from datetime import datetime
import os
import subprocess
import sys

import pandas as pd
import yaml
from filelock import FileLock

from analyze_expanded_sampling import read_samples, source_pools
from ctd_sampling import character_pattern
from prepare_expanded_q5 import build_config, read_json
from run_expanded_campaign import DATASETS, SEEDS
from run_expanded_experiment import EXPANDED, ROOT
from run_nyce_pilot import check_local_models


SCOPE = "subset-20"
MANIFESTS = tuple(EXPANDED / "manifests" / f"{dataset}_{SCOPE}.json" for dataset in DATASETS)


def checked(script, *args):
    subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, check=True)


CONTROL = "character_pattern"
TREATMENT = "character_pattern_tail"
OUTPUT = ROOT / "runs/q5/expanded" / SCOPE / "tail-ablation-b10"


def audit(directory, pool, dataset, method, seed):
    prompts = read_samples(directory / "logs_ctd.jsonl", method, 10, seed, pool)
    for prompt in prompts.values():
        typed = set(prompt["known_type_representatives"])
        available = pool(prompt["source_columns"]) - typed
        sizes = Counter(map(character_pattern, available))
        order = sorted(sizes, key=lambda key: (-sizes[key], key))
        slots = 10 - len(typed)
        selected = [character_pattern(value) for value in prompt["samples"] if value not in typed]
        overflow = len(order) > slots
        if overflow:
            head = slots if method == CONTROL else (slots + 1) // 2
            if selected[:head] != order[:head] or len(set(selected)) != slots:
                raise ValueError(f"Unexpected pattern allocation in {directory}")
        yield dict(dataset=dataset, method=method, seed=seed, source_line=prompt["source_line"],
                   patterns=len(order), slots=slots, overflow=overflow,
                   outside_top_slots=len(set(selected) - set(order[:slots])),
                   below_cutoff_size=sum(sizes[key] < sizes[order[slots - 1]] for key in selected)
                   if overflow else 0)


def run(offline):
    controls, treatments, rows = [], [], []
    for path in MANIFESTS:
        manifest = read_json(path)
        dataset = manifest["dataset_id"]
        pool = source_pools(manifest)
        for seed in SEEDS:
            control = EXPANDED / dataset / SCOPE / f"{CONTROL}_b10_s{seed}"
            controls.append(control)
            rows.extend(audit(control, pool, dataset, CONTROL, seed))
            if offline:
                continue
            expected = yaml.safe_load((control / "run_config.yaml").read_text(encoding="utf-8"))
            check_local_models(expected, ("ctd", "ccta"))
            treatment = control.with_name(f"{TREATMENT}_b10_s{seed}")
            checked("run_expanded_experiment.py", "--manifest", path, "--method", TREATMENT,
                    "--budget", 10, "--seed", seed)
            expected.update(text_ctd_sampling_type=TREATMENT, results_path=str(treatment))
            if expected != yaml.safe_load((treatment / "run_config.yaml").read_text(encoding="utf-8")):
                raise ValueError(f"Unmatched prediction settings for {treatment}")
            treatments.append(treatment)
            rows.extend(audit(treatment, pool, dataset, TREATMENT, seed))

    config = build_config(MANIFESTS, controls + treatments)
    original = yaml.safe_load((OUTPUT.parent / "with-native-cascade/q5_config.yaml").read_text(encoding="utf-8"))
    for key in ("datasets", "sampling", "judge"):
        if config[key] != original[key]:
            raise ValueError(f"Q5 {key} differs from the 56-run evaluation")
    for method in config["methods"]:
        method["settings"].update(comparison="q3_tail", comparison_group="subset20_b10_tail")
    audit_frame = pd.DataFrame(rows)
    print(audit_frame.groupby(["dataset", "method"]).agg(
        prompts=("slots", "size"), overflow=("overflow", "sum"),
        outside_top_slots=("outside_top_slots", "sum"), below_cutoff_size=("below_cutoff_size", "sum")).to_string())
    name = "controls" if offline else "paired"
    stamp = datetime.now().strftime(f"{name}_%Y%m%d_%H%M%S_%f")
    audit_frame.to_csv(OUTPUT / f"{stamp}_sampling.csv", index=False)
    config_path = OUTPUT / f"{stamp}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    target = OUTPUT / stamp
    checked("run_q5_evaluation.py", "--config", config_path, "--output", target,
            *(["--offline"] if offline else []))
    summary = read_json(target / "run_summary.json")
    if summary["columns"] != 353 or summary["experiment_runs"] != len(controls + treatments):
        raise ValueError("Unexpected evaluation scope")
    if not offline:
        metrics = pd.read_csv(target / "metrics.csv")
        scores = ["column_coverage", "annotation_precision_micro", "hit_rate"]
        paired = metrics.pivot(index=["dataset", "scope", "seed"], columns="sampling_method", values=scores)
        delta = paired.xs(TREATMENT, level=1, axis=1) - paired.xs(CONTROL, level=1, axis=1)
        delta.to_csv(target / "paired_deltas.csv")
        print(delta.loc["ALL"].groupby("scope").agg(["mean", "std"]).to_string())
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Audit the six saved controls only.")
    args = parser.parse_args()
    # This campaign only contacts local Ollama. Avoid loading a SOCKS transport.
    for key in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(key, None)
        os.environ.pop(key.lower(), None)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / ".run.lock"), timeout=0):
        run(args.offline)
