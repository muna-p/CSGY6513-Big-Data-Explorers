"""Offline checks for the Q5 metric and multi-seed contracts."""

from io import StringIO
from contextlib import redirect_stderr
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from q5_experiments import experiment_settings, summarize_seeds
from q5_judge import build_request, parse_within_context, request_capacity
import run_nyce_pilot as pilot
from run_q5_evaluation import judge_columns, pooled_prediction_costs, scope_metrics


class EvaluationTests(unittest.TestCase):
    def test_pilot_configs_keep_prediction_runs_isolated(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            upstream = root / "stratyper-main"
            (upstream / "config").mkdir(parents=True)
            data = root / "pilot/nyce_smoke/data"
            data.mkdir(parents=True)
            for name, n in (("borough", 9), ("citywide", 8)):
                (data / f"{name}.csv").write_text(",".join(f"column_{i}" for i in range(n)) + "\n", encoding="utf-8")
            for config in ("pilot_length", "pilot_character_pattern", "pilot_cluster_sampling"):
                target = (Path(temp) / config).resolve()
                filename = f"config/{config}.yaml"
                copyfile(pilot.UPSTREAM / filename, upstream / filename)
                args = ["run_nyce_pilot.py", "--config", f"config/{config}.yaml",
                        "--output-dir", str(target), "--skip-judge"]
                with (patch.object(sys, "argv", args),
                      patch.object(pilot, "UPSTREAM", upstream),
                      patch.object(pilot, "check_local_models") as check,
                      patch.object(pilot, "run") as runner,
                      patch.object(pilot, "verify_and_report") as verify):
                    pilot.main()
                    captured = target / "pilot_config.yaml"
                    saved = yaml.safe_load(captured.read_text(encoding="utf-8"))
                    self.assertEqual(Path(saved["results_path"]), target)
                    self.assertEqual(Path(saved["embedding_path"]), target)
                    self.assertEqual(Path(runner.call_args.args[0][4]), captured)
                    self.assertEqual(len(verify.call_args.args[1]), 17)
                    self.assertEqual(check.call_count, 1)
                    with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                        pilot.main()
                    self.assertEqual(check.call_count, 1)

    def test_incomplete_judgments_and_zero_denominators(self):
        rows = [
            {"kind": "textual", "judgments_json": json.dumps({"alpha": True, "beta": False})},
            {"kind": "textual", "judgments_json": json.dumps({"beta": None})},
            {"kind": "numerical", "judgments_json": "{}"},
        ]
        overall, _, numerical = scope_metrics("test", rows, {})
        self.assertEqual(overall["annotated_columns"], 2)
        self.assertEqual(overall["hit_columns"], 1)
        self.assertEqual(overall["unknown_hit_columns"], 1)
        self.assertEqual(overall["annotation_precision_micro"], 0.5)
        self.assertIsNone(overall["hit_rate"])
        self.assertEqual(numerical["hit_rate"], 0)
        self.assertIsNone(numerical["annotation_precision_micro"])
        self.assertIsNone(numerical["hit_rate_annotated"])

    def test_missing_dataset_run_does_not_count_as_unannotated(self):
        a, b = ("A", "file.csv", "x"), ("B", "file.csv", "x")
        scope = {a: ("textual", {}), b: ("numerical", {})}
        methods = {
            "A-only": ({a: [" A   Label ", "a LABEL", "None"]}, {"A": Path("run_a")}),
            "B-only": ({}, {"B": Path("run_b")}),
        }
        details, records = judge_columns(scope, methods, None, StringIO())
        self.assertEqual([(r["dataset"], r["method"]) for r in details], [("A", "A-only"), ("B", "B-only")])
        self.assertEqual(records[0]["decisions"], {"a label": None})
        self.assertEqual(records[1]["status"], "skipped")

    def test_settings_split_controls_and_ignore_seed_and_output_path(self):
        original = {"text_ctd_sampling_type": "random", "text_ctd_sample_budget": 10, "ctd_sampling_seed": 42,
                    "results_path": "run1", "num_feature_mode": "both", "value_clusters": [0.75]}
        declared = {"comparison": "q2_fixed_budget", "budget_unit": "cluster"}
        first = experiment_settings(original, declared)
        other_seed = experiment_settings(original | {"ctd_sampling_seed": 21, "results_path": "run2"}, declared)
        self.assertEqual(first["setting_id"], other_seed["setting_id"])
        self.assertNotEqual(first["seed"], other_seed["seed"])
        for difference in ({"value_clusters": [0.90]}, {"text_ctd_sample_budget": 5},
                           {"text_ctd_sampling_type": "length"}, {"num_feature_mode": "histogram"},
                           {"min_cluster_size": 4}):
            self.assertNotEqual(first["setting_id"], experiment_settings(original | difference, declared)["setting_id"])
        with self.assertRaisesRegex(ValueError, "conflicts with run setting"):
            experiment_settings(original, declared | {"seed": 99})

    def test_seed_means_use_valid_runs_and_sample_standard_deviation(self):
        metrics = [
            {"dataset": "A", "scope": "overall", "column_coverage": coverage, "hit_rate": hits,
             **experiment_settings({"text_ctd_sampling_type": "random", "ctd_sampling_seed": seed}, {})}
            for seed, coverage, hits in ((42, .25, .2), (21, .75, None), (84, .5, None))
        ]
        summary = {row["metric"]: row for row in summarize_seeds(metrics, [])}
        coverage = summary["column_coverage"]
        self.assertEqual((coverage["n_seeds"], coverage["mean"], coverage["std"]), (3, .5, .25))
        hits = summary["hit_rate"]
        self.assertEqual((hits["n_valid"], hits["mean"], hits["std"]), (1, .2, None))
        precision = summary["annotation_precision_micro"]
        self.assertEqual((precision["n_valid"], precision["mean"], precision["std"]), (0, None, None))

    def test_mixed_embedding_cache_does_not_get_a_runtime_mean(self):
        costs = [
            {"dataset": "A", "phase": "prediction_pipeline", "elapsed_seconds": elapsed,
             "embedding_cache_status": status,
             **experiment_settings({"text_ctd_sampling_type": "length", "ctd_sampling_seed": seed}, {})}
            for seed, elapsed, status in ((42, 30, "built"), (21, 15, "reused"))
        ]
        runtime = next(row for row in summarize_seeds([], costs) if row["metric"] == "elapsed_seconds")
        self.assertEqual(runtime["n_valid"], 2)
        self.assertIsNone(runtime["mean"])
        self.assertIn("cache", runtime["comparison_note"])

    def test_large_judge_requests_reserve_output_without_modifying_small_requests(self):
        options = {"num_ctx": 8192, "num_predict": 512}
        candidates = {f"label {i}": f"label {i}" for i in range(70)}
        _, small = build_request("model", options, {}, dict(list(candidates.items())[:30]))
        ids, large = build_request("model", options, {}, candidates)
        self.assertEqual(small["options"], options)
        self.assertEqual(options["num_predict"], 512)
        self.assertEqual(request_capacity(large, options)["output_token_cap"], 872)
        for response in ({"done": True, "done_reason": "length"},
                         {"done": True, "prompt_eval_count": 8190, "eval_count": 10}):
            decisions, status, error = parse_within_context(response, ids, 8192)
            self.assertEqual(status, "invalid")
            self.assertTrue(all(value is None for value in decisions.values()))
            self.assertIn("limit", error)

    def test_pooled_cost_requires_one_matching_run_per_dataset_and_seed(self):
        rows = [
            {"method": f"length-{seed}", "dataset": dataset, "phase": "prediction_pipeline",
             "total_tokens": tokens, "embedding_cache_status": "reused", **experiment_settings(
                 {"text_ctd_sampling_type": "length", "ctd_sampling_seed": seed}, {})}
            for seed, dataset, tokens in [(42, "A", 12), (42, "B", 18), (21, "A", 100)]
        ]
        pooled, = pooled_prediction_costs(rows, {"A", "B"})
        self.assertEqual((pooled["dataset"], pooled["seed"], pooled["total_tokens"]), ("ALL", 42, 30))
        self.assertIsNone(pooled["output_tokens"])


if __name__ == "__main__":
    unittest.main()
