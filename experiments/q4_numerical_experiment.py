"""Task 4 experiment: numerical column representations (histogram, magnitude, both, weighted)."""

import json
import os
import pickle
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sentence_transformers import util
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "stratyper-main"
SRC = UPSTREAM / "src"
sys.path.insert(0, str(SRC))

from compute_features import NAN_VALUES, compute_numerical_feature_vector  # noqa: E402
from stratyper import Stratyper  # noqa: E402

DATASET_PATH = ROOT / "pilot" / "nyce_smoke" / "data"
METADATA_PATH = ROOT / "pilot" / "nyce_smoke" / "metadata"
OUT_ROOT = ROOT / "runs" / "q4_numerical"


def run_clustering_sweep() -> dict:
    """Compare numerical value communities across feature modes and similarity thresholds."""
    cols = []
    raw_series = []
    for fname in sorted(os.listdir(DATASET_PATH)):
        if not fname.endswith(".csv"):
            continue
        df = pd.read_csv(DATASET_PATH / fname, na_values=NAN_VALUES)
        for col in df.select_dtypes(include=["number"]).columns:
            vals = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            cols.append([fname, col])
            raw_series.append(vals)

    modes = [
        ("both", "both", 0.5, 0.5),
        ("histogram", "histogram", 1.0, 0.0),
        ("magnitude", "magnitude", 0.0, 1.0),
        ("weighted_75_25", "weighted", 0.75, 0.25),
        ("weighted_50_50", "weighted", 0.50, 0.50),
        ("weighted_25_75", "weighted", 0.25, 0.75),
    ]
    thresholds = [0.75, 0.85, 0.90, 0.95]

    sweep = {"columns": cols, "modes": {}}
    for label, mode, wh, wm in modes:
        vecs = np.array([
            compute_numerical_feature_vector(
                s, hist_bins=20, num_feature_mode=mode, num_hist_weight=wh, num_mag_weight=wm
            )
            for s in raw_series
        ])
        norms = np.linalg.norm(vecs, axis=1).tolist()
        # Match Stratyper's get_embeddings_index(..., scale=True) + normalize(..., norm='l2')
        vecs_scaled = StandardScaler().fit_transform(vecs)
        vecs_norm = normalize(vecs_scaled, norm="l2")
        sim = (vecs_norm @ vecs_norm.T).tolist()
        by_thresh = {}
        for th in thresholds:
            comms = util.community_detection(vecs_norm, threshold=th, min_community_size=2)
            by_thresh[str(th)] = {
                "num_communities": len(comms),
                "communities": [[cols[i] for i in c] for c in comms],
            }
        sweep["modes"][label] = {
            "dim": int(vecs.shape[1]),
            "raw_l2_norms": [round(x, 4) for x in norms],
            "cosine_similarity": [[round(x, 4) for x in row] for row in sim],
            "thresholds": by_thresh,
        }
    return sweep


def run_pipeline_variant(
    name: str,
    num_feature_mode: str,
    value_threshold: float,
    num_hist_weight: float = 0.5,
    num_mag_weight: float = 0.5,
) -> dict:
    """Run full StraTyper pipeline + LLM-as-a-judge for one numerical feature variant."""
    res_dir = OUT_ROOT / name
    res_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434/v1"

    started = monotonic()
    st = Stratyper(
        dataset_path=str(DATASET_PATH),
        respath=str(res_dir),
        metadata_path=str(METADATA_PATH),
        other_annotations_paths=None,
        thresholds={"name_clusters": [0.75], "value_clusters": [value_threshold]},
        number_of_samples_ctd=10,
        number_of_samples_ccta=10,
        number_of_rows_ccta=3,
        number_of_rows_judge=10,
        min_cluster_size=2,
        sampling_type="length",
        providers={"ctd": "ollama", "ccta": "ollama", "judge": "ollama"},
        models={
            "ctd": "qwen2.5:3b",
            "ccta": "qwen2.5:3b",
            "judge": "qwen2.5:3b",
            "embedding_model": "all-MiniLM-L6-v2",
        },
        temperatures={"ctd": 0.3, "ccta": 0.0, "judge": 0.0},
        context="most_frequent_5",
        ccta_refinement=False,
        num_feature_mode=num_feature_mode,
        num_hist_weight=num_hist_weight,
        num_mag_weight=num_mag_weight,
    )

    st.compute_clusters(embedding_path=str(res_dir), print_progress=False, recompute=True)
    st.column_type_discovery(print_progress=False)
    st.closed_cta(print_progress=False)
    st.combine_annotations()
    st.load_columns_descriptions()
    eval_df = st.evaluate(restart=True, store_dict=True)
    eval_df.to_csv(res_dir / "evaluation_results.csv", index=False)
    elapsed_s = round(monotonic() - started, 2)

    with (res_dir / "all_annotations.pickle").open("rb") as f:
        annotations = pickle.load(f)
    with (res_dir / "semantic_types.pickle").open("rb") as f:
        semantic_types = pickle.load(f)

    num_value_comms = [
        c for c in st.communities_values_columns[value_threshold]
        if c and st._is_num[c[0][0]][c[0][1]]
    ]
    num_combined = [
        [list(col) for col in c]
        for c in st.clusters_combined[(0.75, value_threshold)]
        if c and st._is_num[c[0][0]][c[0][1]]
    ]
    num_annotations = {
        tbl: {col: vals for col, vals in cols.items() if st._is_num[tbl][col]}
        for tbl, cols in annotations.items()
    }

    return {
        "name": name,
        "num_feature_mode": num_feature_mode,
        "value_threshold": value_threshold,
        "num_hist_weight": num_hist_weight,
        "num_mag_weight": num_mag_weight,
        "elapsed_s": elapsed_s,
        "num_value_communities": num_value_comms,
        "num_combined_clusters": num_combined,
        "num_semantic_types": sorted(semantic_types["numeric"]),
        "num_annotations": num_annotations,
        "evaluation": eval_df.to_dict(orient="records"),
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sweep = run_clustering_sweep()
    (OUT_ROOT / "clustering_comparison.json").write_text(json.dumps(sweep, indent=2), encoding="utf-8")

    variants = [
        ("both_t75", "both", 0.75, 0.5, 0.5),
        ("histogram_t75", "histogram", 0.75, 1.0, 0.0),
        ("magnitude_t75", "magnitude", 0.75, 0.0, 1.0),
        ("weighted_50_50_t75", "weighted", 0.75, 0.5, 0.5),
        ("histogram_t90", "histogram", 0.90, 1.0, 0.0),
        ("weighted_50_50_t90", "weighted", 0.90, 0.5, 0.5),
    ]
    results = []
    for name, mode, vt, wh, wm in variants:
        print(f"Running pipeline variant: {name}...", flush=True)
        res = run_pipeline_variant(name, mode, vt, wh, wm)
        results.append(res)
        print(f"  done in {res['elapsed_s']}s | eval={res['evaluation']}", flush=True)

    (OUT_ROOT / "pipeline_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
