"""Run or profile one fixed StraTyper dataset scope with a local Ollama model."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
import traceback
from urllib.request import urlopen

import yaml
from filelock import FileLock

from run_nyce_pilot import BASE_URL, ROOT, UPSTREAM, check_local_models


EXPANDED = ROOT / "runs" / "expanded_experiments"
CONFIG = UPSTREAM / "config" / "pilot_cluster_sampling.yaml"


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


class Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, data):
        self.log.write(data)
        self.log.flush()
        return self.console.write(data)

    def flush(self):
        self.console.flush()
        self.log.flush()


def build_config(args, manifest, results):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if set(config["providers"].values()) != {"ollama"}:
        raise ValueError("Expanded prediction requires local Ollama providers.")
    thresholds = config["name_clusters"], config["value_clusters"]
    if not thresholds[0] or len(thresholds[0]) != len(thresholds[1]):
        raise ValueError("Provide equally sized, nonempty name and value threshold lists.")
    dataset_path = (ROOT / manifest["dataset_path"]).resolve()
    files = {path.name for path in dataset_path.glob("*.csv")}
    expected = {table["table"] for table in manifest["tables"]}
    if files != expected or len(files) != len(manifest["tables"]) or not files:
        raise ValueError(f"Staged tables differ from the manifest: {sorted(files ^ expected)}")
    cache_key = sha256(json.dumps(sorted((table["table"], table["sha256"]) for table in manifest["tables"]),
                                  ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    metadata = manifest.get("metadata_path")
    config.update(dataset_path=str(dataset_path), metadata_path=str((ROOT / metadata).resolve()) if metadata else None,
                  results_path=str(results), embedding_path=str(EXPANDED / "embedding_cache" / cache_key),
                  other_annotations_paths=None, num_feature_mode=config.get("num_feature_mode", "both"),
                  ctd_response_attempts=2)
    if args.method == "baseline":
        for key in ("text_ctd_sampling_type", "text_ctd_sampling_scope", "text_ctd_sample_budget", "ctd_sampling_seed"):
            config.pop(key, None)
        config["number_of_samples_ctd"] = args.budget
    else:
        config.update(text_ctd_sampling_type=args.method, text_ctd_sampling_scope="cluster",
                      text_ctd_sample_budget=args.budget, ctd_sampling_seed=args.seed)
    return config


def source_columns(pipeline):
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    fields = {}
    for table, dtypes in pipeline.column_dtypes.items():
        for column, dtype in dtypes.items():
            kind = "other" if is_bool_dtype(dtype) else "numerical" if is_numeric_dtype(dtype) else "textual"
            fields[table, column] = kind
    return fields


def cluster_profile(pipeline, fields):
    """Count candidate work under the assumption that first-pass CTD returns types."""
    first = next(iter(pipeline.clusters_combined.values()))
    assigned = {column for cluster in first for column in cluster}
    details = []
    for (name, value), combined in pipeline.clusters_combined.items():
        name_groups = pipeline.communities_names_columns[name]
        value_groups = pipeline.communities_values_columns[value]

        def neighbors(groups):
            result = set()
            for group in groups:
                columns = {tuple(column) for column in group}
                if columns & assigned:
                    result.update(columns - assigned)
            return result

        text_num_mixed = Counter()
        for cluster in combined:
            kinds = {pipeline._is_num[table][column] for table, column in cluster}
            text_num_mixed["mixed" if len(kinds) == 2 else "numerical" if True in kinds else "textual"] += 1
        name_possible, value_possible = neighbors(name_groups), neighbors(value_groups)
        ccta_columns = {column for column in name_possible | value_possible
                        if column in name_possible or not pipeline._is_num[column[0]][column[1]]}
        ccta_call_slots = sum(1 if pipeline._is_num[table][column] else
                              1 + int((table, column) in name_possible) + int((table, column) in value_possible)
                              for table, column in ccta_columns)
        details.append(dict(name_threshold=name, value_threshold=value, name_clusters=len(name_groups),
                            value_clusters=len(value_groups), combined_ctd_clusters=len(combined),
                            ctd_clusters_by_kind={k: text_num_mixed[k] for k in ("textual", "numerical", "mixed")},
                            columns_in_combined=sum(map(len, combined)),
                            max_columns_in_cluster=max(map(len, combined), default=0),
                            later_clusters_with_new_columns=sum(len(set(cluster) - assigned) >= 2 for cluster in combined),
                            stage_2_candidate_columns_from_first_pass_assignment=len(ccta_columns),
                            stage_2_candidate_columns_by_kind=dict(Counter(fields[column] for column in ccta_columns)),
                            stage_2_call_slots_from_first_pass_assignment=ccta_call_slots))
    return details


def coverage(fields, annotations):
    predicted = set()
    for table, columns in annotations.items():
        for column, labels in columns.items():
            field = table, column
            if field not in fields:
                raise ValueError(f"Annotation outside staged input: {field}")
            labels = [labels] if isinstance(labels, str) else labels or []
            if any(isinstance(label, str) and label.strip() and label.strip().casefold() != "none" for label in labels):
                predicted.add(field)
    return {kind: dict(columns=len(members), predicted=len(members & predicted),
                       coverage=len(members & predicted) / len(members) if members else None)
            for kind in ("overall", "textual", "numerical", "other")
            for members in [{field for field, dtype in fields.items() if kind in ("overall", dtype)}]}


def log_costs(paths):
    costs = Counter({"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "model_seconds": 0.0,
                     "elapsed_seconds": 0.0, "invalid_answers": 0, "exhausted_attempts": 0})
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                costs["llm_calls"] += 1
                costs["invalid_answers"] += record.get("valid_answer") is False
                costs["exhausted_attempts"] += bool(record.get("exhausted_attempts"))
                for field in ("input_tokens", "output_tokens", "model_seconds", "elapsed_seconds"):
                    costs[field] += record[field]
    return dict(costs)


def run_one(args):
    started = perf_counter()
    manifest_path = args.manifest.resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    identifier, scope = manifest["dataset_id"], manifest["scope"]
    run_name = f"{args.method}_b{args.budget}_s{args.seed}"
    default = (EXPANDED / "benchmarks" / identifier / scope / "preflight" if args.preflight
               else EXPANDED / identifier / scope / run_name)
    results = (args.output_dir or default).resolve()
    config = build_config(args, manifest, results)
    identity = dict(dataset_id=identifier, scope=scope, method=args.method, budget=args.budget, seed=args.seed,
                    budget_unit="legacy_cluster" if args.method == "baseline" else "cluster",
                    manifest=str(manifest_path), manifest_sha256=sha256(manifest_bytes).hexdigest(),
                    preflight=args.preflight)
    results.mkdir(parents=True, exist_ok=True)
    with FileLock(str(results / ".run.lock"), timeout=0):
        run_in_results(args, started, manifest, config, identity, results, run_name)


def run_in_results(args, started, manifest, config, identity, results, run_name):
    identifier, scope = identity["dataset_id"], identity["scope"]
    summary_path, config_path = results / "run_summary.json", results / "run_config.yaml"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    if previous:
        if any(previous[key] != value for key, value in identity.items()) or config != yaml.safe_load(config_path.read_text(encoding="utf-8")):
            raise ValueError(f"Run directory already belongs to a different configuration: {results}")
        if previous["status"] == "preflight_complete" or (previous["status"] == "complete" and (results / "all_annotations.pickle").is_file()):
            print(f"Already completed: {results}")
            return
    elif any(path.name != ".run.lock" for path in results.iterdir()):
        raise ValueError(f"Run directory contains untracked results: {results}")

    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary = dict(identity, status="running", started_at=datetime.now(UTC).isoformat(), config=str(config_path),
                   python=sys.version.split()[0], os=platform.platform(), models=config["models"],
                   numerical_representation=config["num_feature_mode"], dataset_path=config["dataset_path"],
                   metadata_path=config["metadata_path"])
    profile = dict(previous.get("profile", {})) if previous else {}
    write_json(summary_path, summary)
    with ((results / "prediction_runtime.log").open("a", encoding="utf-8") as log,
          redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log))):
        try:
            print(f"{summary['started_at']} {identifier} {scope} {run_name} {results}", flush=True)
            os.environ["OLLAMA_BASE_URL"] = f"{BASE_URL}/v1"
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            random.seed(0)  # Match legacy paths across compared methods and sampling seeds.
            if not args.preflight:
                check_local_models(config, ("ctd", "ccta"))
            validation_started = perf_counter()
            for table in manifest["tables"]:
                with (Path(config["dataset_path"]) / table["table"]).open("rb") as handle:
                    if file_digest(handle, "sha256").hexdigest() != table["sha256"]:
                        raise ValueError(f"Staged table differs from manifest hash: {table['table']}")
            profile["input_validation_seconds"] = perf_counter() - validation_started
            import_started = perf_counter()
            sys.path.insert(0, str(UPSTREAM / "src"))
            from compute_features import _get_device
            from stratyper import Stratyper

            profile["import_seconds"] = perf_counter() - import_started
            summary["embedding_device"] = _get_device()
            load_started = perf_counter()
            pipeline = Stratyper.from_config(config, lazy_frames=True)
            fields = source_columns(pipeline)
            profile["load_seconds"] = perf_counter() - load_started
            summary["totals"] = dict(tables=len(pipeline.table_rows), rows=sum(pipeline.table_rows.values()),
                                     columns=len(fields), **dict(Counter(fields.values())))
            cache_lock = Path(config["embedding_path"]) / ".build.lock"
            cache_lock.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(cache_lock)):
                pipeline.compute_clusters(config["embedding_path"],
                                          resume_value_embeddings=scope == "full" and args.method == "baseline")
            profile.update(embedding_seconds=pipeline.embedding_elapsed_seconds,
                           clustering_seconds=pipeline.clustering_elapsed_seconds,
                           clusters=cluster_profile(pipeline, fields))
            summary["embedding_cache"] = pipeline.embedding_cache
            states = set(pipeline.embedding_cache.values())
            cache_status = next(iter(states)) if len(states) == 1 else "partially_built"
            print(json.dumps(profile, ensure_ascii=False), flush=True)
            if args.preflight:
                summary["status"] = "preflight_complete"
                return

            print("Starting Semantic Type Discovery...", flush=True)
            write_json(summary_path, dict(summary, profile=profile, current_phase="ctd"))
            stage_started = perf_counter()
            pipeline.column_type_discovery()
            profile.setdefault("discovery_seconds", perf_counter() - stage_started)
            print("Semantic Type Discovery Completed. Starting Closed-Set Column Type Annotation...", flush=True)
            write_json(summary_path, dict(summary, profile=profile, current_phase="ccta"))
            stage_started = perf_counter()
            pipeline.closed_cta()
            profile.setdefault("closed_cta_seconds", perf_counter() - stage_started)
            write_json(summary_path, dict(summary, profile=profile, current_phase="save"))
            save_started = perf_counter()
            pipeline.combine_annotations()
            summary["coverage"] = coverage(fields, pipeline.annotations["all"])
            summary["semantic_types"] = len(pipeline.semantic_types["numeric"] | pipeline.semantic_types["non_numeric"])
            try:
                with urlopen(f"{BASE_URL}/api/ps", timeout=5) as response:
                    summary["ollama_running_models"] = json.load(response).get("models", [])
            except (OSError, ValueError) as error:
                summary["ollama_device_probe_error"] = str(error)
            ctd = log_costs(results.glob("logs_ctd.jsonl"))
            by_phase = {path.stem: log_costs([path]) for path in sorted(results.glob("logs_*ccta.jsonl"))}
            ccta = log_costs(results.glob("logs_*ccta.jsonl"))
            profile.update(ctd_calls=ctd, ccta_calls_by_phase=by_phase)
            refinement_seconds = sum(cost["elapsed_seconds"] for phase, cost in by_phase.items() if phase != "logs_stage_2_ccta")
            ctd_seconds = max(0, profile["discovery_seconds"] - refinement_seconds)
            ccta_seconds = profile["closed_cta_seconds"] + refinement_seconds
            (results / "token_usage.txt").write_text(
                "".join(f"Total {name} {direction} tokens: {cost[f'{direction}_tokens']}\n"
                        for name, cost in (("CTD", ctd), ("CCTA", ccta)) for direction in ("input", "output")), encoding="utf-8")
            profile["save_seconds"] = perf_counter() - save_started
            counts = {name: ctd[name] + ccta[name] for name in ("input_tokens", "output_tokens", "llm_calls")}
            write_json(results / "phase_costs.json", dict(
                prediction_pipeline=dict(elapsed_seconds=perf_counter() - started, embedding_cache_status=cache_status, **counts),
                ctd=dict(ctd, elapsed_seconds=ctd_seconds), ccta=dict(ccta, elapsed_seconds=ccta_seconds)))
            print(f"Coverage: {summary['coverage']['overall']}", flush=True)
            summary["status"] = "complete"
        except BaseException as error:
            summary.update(status="failed", error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            raise
        finally:
            summary.update(profile=profile, elapsed_seconds=perf_counter() - started, ended_at=datetime.now(UTC).isoformat())
            write_json(summary_path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--method", choices=("baseline", "random", "length", "character_pattern",
                                            "character_pattern_tail"), default="length")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Build embeddings and clusters without calling a model.")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    if os.environ.get("PYTHONHASHSEED") != "0":
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
        raise SystemExit(subprocess.call([sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env=env))
    run_one(args)


if __name__ == "__main__":
    main()
