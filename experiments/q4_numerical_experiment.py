"""Compare Q4 numerical value representations on one dataset without LLM calls."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from sentence_transformers import util
import yaml

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "stratyper-main"
sys.path.insert(0, str(UPSTREAM / "src"))

from compute_features import (NUM_FEATURE_MODES, NUM_HIST_BINS, compute_numerical_column_embeddings,
                              normalize_numerical_features)
from utils import get_embeddings_index


VARIANTS = [
    ("both", "both", 0.5, 0.5),
    ("histogram", "histogram", 1.0, 0.0),
    ("magnitude", "magnitude", 0.0, 1.0),
    ("weighted_75_25", "weighted", 0.75, 0.25),
    ("weighted_50_50", "weighted", 0.50, 0.50),
    ("weighted_25_75", "weighted", 0.25, 0.75),
]
PIPELINE_VARIANTS = [
    ("both_t75", "both", 0.75, 0.5, 0.5),
    ("histogram_t75", "histogram", 0.75, 1.0, 0.0),
    ("magnitude_t75", "magnitude", 0.75, 0.0, 1.0),
    ("weighted_50_50_t75", "weighted", 0.75, 0.5, 0.5),
    ("histogram_t90", "histogram", 0.90, 1.0, 0.0),
    ("weighted_50_50_t90", "weighted", 0.90, 0.5, 0.5),
]


def run_clustering_sweep(dataset_path, thresholds, minimum_size):
    vectors_by_mode = {
        mode: get_embeddings_index(compute_numerical_column_embeddings(dataset_path, num_feature_mode=mode), scale=False)
        for mode in NUM_FEATURE_MODES
    }
    columns = list(vectors_by_mode["both"][1].values())
    if not columns:
        raise ValueError(f"No numerical columns in {dataset_path}")

    modes = {}
    for label, mode, wh, wm in VARIANTS:
        vectors, index = vectors_by_mode[mode]
        unit = normalize_numerical_features(vectors, mode, wh, wm)
        per_threshold = {}
        for threshold in thresholds:
            groups = util.community_detection(unit, threshold=threshold, min_community_size=minimum_size)
            per_threshold[str(threshold)] = [[index[i] for i in group] for group in groups]
        modes[label] = {
            "num_feature_mode": mode,
            "num_hist_weight": wh if mode == "weighted" else None,
            "num_mag_weight": wm if mode == "weighted" else None,
            "dimension": unit.shape[1],
            "cosine_similarity": (unit @ unit.T).round(6).tolist(),
            "value_communities": per_threshold,
        }
    return {
        "dataset_path": str(dataset_path),
        "hist_bins": NUM_HIST_BINS,
        "value_thresholds": thresholds,
        "min_cluster_size": minimum_size,
        "columns": columns,
        "modes": modes,
    }


def write_pipeline_configs(out, dataset_path, metadata_path, minimum_size):
    """Generate isolated full-pipeline variants for the existing pilot runner."""
    config_dir = out / "configs"
    config_dir.mkdir()
    base = yaml.safe_load((UPSTREAM / "config" / "pilot_length.yaml").read_text(encoding="utf-8"))
    base.update(dataset_path=relative_to_upstream(dataset_path),
                metadata_path=relative_to_upstream(metadata_path) if metadata_path else None,
                name_clusters=[0.75], min_cluster_size=minimum_size)
    for name, mode, threshold, wh, wm in PIPELINE_VARIANTS:
        results_path = relative_to_upstream(out / "pipeline" / name)
        config = dict(base, results_path=results_path, embedding_path=results_path,
                      value_clusters=[threshold], num_feature_mode=mode, num_hist_weight=wh, num_mag_weight=wm)
        (config_dir / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def relative_to_upstream(path):
    """StraTyper interprets configuration paths from its source directory."""
    if path.anchor != UPSTREAM.anchor:
        return path.as_posix()
    return Path(os.path.relpath(path, UPSTREAM)).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "pilot" / "nyce_smoke" / "data")
    parser.add_argument("--metadata-dir", type=Path, help="Defaults to metadata/ next to the data directory when present.")
    parser.add_argument("--output-dir", type=Path, help="A new directory for this sweep.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.75, 0.85, 0.90, 0.95])
    parser.add_argument("--min-cluster-size", type=int, default=2)
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    out = (args.output_dir or ROOT / "runs" / "q4_sweeps" / run_id).resolve()
    if out.exists():
        parser.error(f"Output path already exists: {out}")
    if any(not 0 <= th <= 1 for th in args.thresholds) or args.min_cluster_size < 1:
        parser.error("Thresholds must be between 0 and 1 and cluster size must be positive.")

    data_dir = args.data_dir.resolve()
    metadata_dir = args.metadata_dir.resolve() if args.metadata_dir else data_dir.parent / "metadata"
    sweep = run_clustering_sweep(data_dir, args.thresholds, args.min_cluster_size)
    out.mkdir(parents=True)
    report = out / "clustering_comparison.json"
    report.write_text(json.dumps(sweep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_pipeline_configs(out, data_dir, metadata_dir if metadata_dir.is_dir() else None, args.min_cluster_size)
    print(f"Evaluated {len(sweep['columns'])} numerical columns. Results saved to {report}")
    print(f"Full-pipeline configurations: {out / 'configs'}")


if __name__ == "__main__":
    main()
