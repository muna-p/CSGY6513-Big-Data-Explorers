"""Track the settings of an experiment and summarize independent seed results."""

from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean, stdev


SETTING_FIELDS = (
    "comparison", "comparison_group", "sampling_method", "sampling_budget",
    "budget_unit", "numerical_representation", "clustering_threshold",
)
PATH_FIELDS = {"dataset_path", "metadata_path", "embedding_path", "results_path", "other_annotations_paths"}
SEED_FIELDS = {"ctd_sampling_seed", "seed"}
JUDGE_FIELDS = {"number_of_samples_judge", "number_of_rows_judge"}
QUALITY_METRICS = (
    "column_coverage", "annotation_precision_micro", "hit_rate", "hit_rate_annotated",
    "predicted_types", "singleton_predicted_types", "assignments_per_predicted_type",
)
COST_METRICS = (
    "elapsed_seconds", "input_tokens", "output_tokens", "total_tokens", "llm_calls",
    "observed_sample_values", "observed_known_representatives",
)


def experiment_settings(config, declared):
    text_sampler = config.get("text_ctd_sampling_type")
    thresholds = (config.get("value_clusters") or [])
    fields = {
        "comparison": None, "comparison_group": None,
        "sampling_method": text_sampler or config.get("sampling_type"),
        "sampling_budget": (config.get("text_ctd_sample_budget") if text_sampler
                            else config.get("number_of_samples_ctd")),
        "budget_unit": config.get("text_ctd_sampling_scope", "column" if text_sampler else "legacy_cluster") if config else None,
        "seed": config.get("ctd_sampling_seed") if text_sampler else None,
        "numerical_representation": config.get("num_feature_mode", "both") if config else None,
        "clustering_threshold": thresholds[0] if len(thresholds) == 1 else (json.dumps(thresholds) if thresholds else None),
    }
    explicit = {
        "sampling_method": bool(text_sampler or config.get("sampling_type")),
        "sampling_budget": ("text_ctd_sample_budget" if text_sampler else "number_of_samples_ctd") in config,
        "budget_unit": "text_ctd_sampling_scope" in config,
        "seed": bool(text_sampler) and "ctd_sampling_seed" in config,
        "numerical_representation": "num_feature_mode" in config,
        "clustering_threshold": bool(thresholds),
    }
    for field, configured in explicit.items():
        if configured and field in declared and declared[field] != fields[field]:
            raise ValueError(f"Declared {field} {declared[field]!r} conflicts with run setting {fields[field]!r}")
    fields.update({key: declared[key] for key in (*SETTING_FIELDS, "seed") if key in declared})
    controls = {key: value for key, value in config.items()
                if key not in PATH_FIELDS | SEED_FIELDS | JUDGE_FIELDS}
    for key in ("models", "providers", "temperatures"):
        if key in controls:
            controls[key] = {phase: value for phase, value in controls[key].items() if phase != "judge"}
    extra = {key: value for key, value in declared.items() if key not in (*SETTING_FIELDS, "seed")}
    payload = {"settings": {key: fields[key] for key in SETTING_FIELDS},
               "pipeline": controls, "extra_controls": extra}
    serialized = json.dumps(payload, sort_keys=True, default=str)
    fields["setting_id"] = sha256(serialized.encode("utf-8")).hexdigest()[:16]
    fields["controls_json"] = serialized
    return fields


def summarize_seeds(metrics, costs, manual=()):
    groups = defaultdict(list)
    for rows, category, scope_field, names in (
        (metrics, "quality", "scope", QUALITY_METRICS),
        (costs, "cost", "phase", COST_METRICS),
        (manual, "manual", "scope", ("manual_precision", "manual_recall", "manual_f1", "manual_hit_rate",
                                    "human_llm_agreement")),
    ):
        for row in rows:
            if row["seed"] is not None and row["setting_id"]:
                groups[category, row["dataset"], row[scope_field], row["setting_id"]].append((row, names))

    for (category, dataset, scope, setting_id), group in sorted(groups.items()):
        observations = [row for row, _ in group]
        seed_count = len({row["seed"] for row in observations})
        if seed_count != len(observations):
            raise ValueError(f"Duplicate seed for {dataset}/{category}/{scope}/{setting_id}")
        for metric in group[0][1]:
            valid = [row[metric] for row in observations if row.get(metric) is not None]
            note = None
            if scope == "prediction_pipeline" and metric == "elapsed_seconds" and len(valid) > 1:
                states = {row.get("embedding_cache_status") for row in observations if row.get(metric) is not None}
                if None in states or len(states) > 1:
                    note = "Use per-run timings because embedding cache states differ or are unverified"
            yield {"dataset": dataset, "scope": scope, "setting_id": setting_id,
                   **{field: observations[0][field] for field in SETTING_FIELDS},
                   "category": category, "metric": metric, "n_seeds": seed_count, "n_valid": len(valid),
                   "mean": mean(valid) if valid and not note else None,
                   "std": stdev(valid) if len(valid) > 1 and not note else None, "comparison_note": note}
