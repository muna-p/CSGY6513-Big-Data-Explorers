"""Run a local StraTyper benchmark or one named experiment grid."""

import argparse
from itertools import product
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RUNS = Path("runs/expanded_experiments")
DATASETS = ("NYC-E", "NYC-CG")
METHODS = ("random", "length", "character_pattern")
SEEDS = (42, 21, 84)
CASCADE = Path("stratyper-main/config/expanded_baseline_cascade.yaml")


def jobs(mode, scope):
    if mode == "baseline":
        yield "baseline", 10, 42, True
    elif mode == "preflight":
        yield "length", 10, 42, False
    else:
        budgets = (10,) if mode == "controlled" else (5, 20)
        yield from ((method, budget, seed, False)
                    for method, budget, seed in product(METHODS, budgets, SEEDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "baseline", "controlled", "sensitivity"))
    parser.add_argument("--scope", choices=("subset-20",), default="subset-20")
    parser.add_argument("--dataset", action="append", choices=DATASETS, help="Defaults to both datasets.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scope = args.scope

    failures = []
    for dataset in dict.fromkeys(args.dataset or DATASETS):
        manifest = RUNS / "manifests" / f"{dataset}_{scope}.json"
        if not args.dry_run and not (ROOT / manifest).is_file():
            parser.error(f"Missing staged manifest: {manifest}")
        for method, budget, seed, cascade in jobs(args.mode, scope):
            name = "baseline_cascade" if cascade else f"{method}_b{budget}_s{seed}"
            if args.mode == "preflight":
                output = RUNS / "benchmarks" / dataset / scope / (
                    "preflight"
                )
            else:
                output = RUNS / dataset / scope / name
            command = [
                sys.executable, "-u", "run_expanded_experiment.py",
                "--manifest", str(manifest), "--method", method,
                "--budget", str(budget), "--seed", str(seed),
                "--output-dir", str(output),
            ]
            if cascade:
                command.extend(("--config", str(CASCADE)))
            if args.mode == "preflight":
                command.append("--preflight")
            print(subprocess.list2cmdline(command), flush=True)
            if not args.dry_run and subprocess.run(command, cwd=ROOT).returncode:
                failures.append(str(output))
    if failures:
        print("Failed runs:\n" + "\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
