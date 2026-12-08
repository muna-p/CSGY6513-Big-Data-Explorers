"""Build a Q5 configuration from fixed input manifests and completed prediction runs."""

import argparse
from itertools import product
from pathlib import Path
import json

import yaml

from run_q5_evaluation import DEFAULT_CONFIG, ROOT, fingerprint
from run_expanded_campaign import DATASETS, METHODS, SEEDS


def repo_path(value):
    return (ROOT / value).resolve()


def display_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_config(manifest_paths, run_dirs):
    manifests, datasets, methods = {}, [], {}
    for path in manifest_paths:
        manifest = read_json(path)
        dataset = manifest["dataset_id"]
        if dataset in manifests:
            raise ValueError(f"Supply one input scope for {dataset} in a Q5 invocation.")
        tables = []
        for table in manifest["tables"]:
            data = repo_path(table["path"])
            if fingerprint(data) != table["sha256"]:
                raise ValueError(f"Staged CSV differs from its input manifest: {data}")
            entry = {"data": display_path(data)}
            if table["metadata"]:
                metadata = repo_path(table["metadata"])
                if table.get("metadata_sha256") and fingerprint(metadata) != table["metadata_sha256"]:
                    raise ValueError(f"Staged metadata differs from its input manifest: {metadata}")
                entry["metadata"] = display_path(metadata)
            tables.append(entry)
        manifests[dataset] = manifest, fingerprint(path)
        datasets.append({"id": dataset, "tables": tables})

    scopes = {manifest["scope"] for manifest, _ in manifests.values()}
    if len(scopes) != 1:
        raise ValueError("Use a separate Q5 invocation for each scope.")
    scope = scopes.pop()
    used_datasets = set()
    for directory in run_dirs:
        run = read_json(directory / "run_summary.json")
        dataset = run["dataset_id"]
        if dataset not in manifests:
            raise ValueError(f"No input manifest for {dataset}: {directory}")
        manifest, manifest_hash = manifests[dataset]
        if run["status"] != "complete" or not (directory / "all_annotations.pickle").is_file():
            raise ValueError(f"Prediction run is incomplete: {directory}")
        if run["scope"] != scope or run["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Run input manifest differs from the supplied Q5 scope: {directory}")
        config_path = directory / "run_config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        if repo_path(config["dataset_path"]) != repo_path(manifest["dataset_path"]):
            raise ValueError(f"CSV directory in the actual run config differs from the manifest: {directory}")
        if config.get("metadata_path") and repo_path(config["metadata_path"]) != repo_path(manifest["metadata_path"]):
            raise ValueError(f"Metadata directory in the actual run config differs from the manifest: {directory}")
        if any(table["metadata"] for table in manifest["tables"]) and not config.get("metadata_path"):
            raise ValueError(f"Run config omitted available metadata: {directory}")
        if run["method"] == "baseline":
            method_id = "original_stratyper_baseline"
            comparison, cohort = "baseline", "legacy"
        else:
            method_id = f"controlled_{run['method']}_b{run['budget']}_s{run['seed']}"
            comparison = "q2_fixed_budget" if run["budget"] == 10 else "q3_budget"
            cohort = "controlled"
        method = methods.setdefault(method_id, {
            "id": method_id,
            "settings": {"comparison": comparison, "comparison_group": f"expanded_{scope}_{cohort}"},
            "runs": {},
        })
        if dataset in method["runs"]:
            raise ValueError(f"Multiple prediction runs for {dataset}/{method_id}.")
        source = {
            "directory": display_path(directory), "config": display_path(config_path),
            "data_directory": display_path(repo_path(config["dataset_path"])),
        }
        if config.get("metadata_path"):
            source["metadata_directory"] = display_path(repo_path(config["metadata_path"]))
        method["runs"][dataset] = source
        used_datasets.add(dataset)
    if used_datasets != set(manifests):
        raise ValueError(f"Supply a completed run for every manifest: {sorted(set(manifests) - used_datasets)}")

    defaults = yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text(encoding="utf-8-sig"))
    return {
        "datasets": datasets,
        "methods": list(methods.values()),
        "sampling": defaults["sampling"],
        "judge": defaults["judge"],
        "cache_directory": f"runs/q5/expanded/{scope}/cache",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", help="One fixed input manifest per collection.")
    parser.add_argument("--runs", nargs="+", help="Directories of completed prediction runs.")
    parser.add_argument("--paper-grid", action="store_true", help="Use the 54 controlled and 2 native subset-20 runs.")
    parser.add_argument("--output", required=True, help="Path to a new Q5 configuration YAML.")
    args = parser.parse_args()
    if args.paper_grid:
        if args.manifests or args.runs:
            parser.error("--paper-grid sets the manifests and run directories.")
        expanded = Path("runs/expanded_experiments")
        args.manifests = [expanded / "manifests" / f"{d}_subset-20.json" for d in DATASETS]
        names = [f"{m}_b{b}_s{s}" for m,b,s in product(METHODS,(5,10,20),SEEDS)]
        args.runs = [expanded/d/"subset-20"/name for d in DATASETS for name in (*names, "baseline_cascade")]
    elif not args.manifests or not args.runs:
        parser.error("Provide --paper-grid or both --manifests and --runs.")
    config = build_config([repo_path(value) for value in args.manifests], [repo_path(value) for value in args.runs])
    output = repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    print(f"{len(config['datasets'])} collections, {len(config['methods'])} method/seed combinations. {output}")


if __name__ == "__main__":
    main()
