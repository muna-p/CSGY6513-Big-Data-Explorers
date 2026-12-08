"""Exercise the shared text budget and its integration into a CTD prompt."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stratyper-main" / "src"))
from ctd_sampling import sample_cluster_values
from llm_inference import cluster_type_annotation


class ClusterSamplingTest(unittest.TestCase):
    def test_budget_seed_and_known_representatives(self):
        values = [f"{i:02d}" for i in range(30)] + [f"X-{i}" for i in range(15)]
        index = {value: {f"type{number}"} for number, value in enumerate(values[:10])}
        for method in ("random", "length", "character_pattern", "character_pattern_tail"):
            for budget in (5, 10, 20):
                outputs = []
                for seed in (42, 21, 84):
                    samples, representatives = sample_cluster_values(values, method, budget, seed, index)
                    self.assertEqual((samples, representatives),
                                     sample_cluster_values(list(reversed(values)), method, budget, seed, index))
                    self.assertEqual(len(set(samples)), budget)
                    self.assertEqual(len(samples), budget)
                    self.assertEqual(len(representatives), budget // 2)
                    self.assertTrue(set(representatives) <= set(index) & set(samples))
                    outputs.append(tuple(samples))
                self.assertGreater(len(set(outputs)), 1)

    def test_tail_quota_only_when_patterns_overflow(self):
        values = ["X" * length for length in range(1, 31)]
        for seed in (42, 21, 84):
            control, _ = sample_cluster_values(values, "character_pattern", 5, seed)
            tail, _ = sample_cluster_values(values, "character_pattern_tail", 5, seed)
            self.assertEqual(tail[:3], control[:3])
            self.assertEqual(len(set(tail)), 5)
            self.assertEqual(tail, sorted(tail, key=len))
            self.assertTrue(set(tail) - set(control))
            small = ["A", "B", "C", "11", "12", "13"]
            self.assertEqual(sample_cluster_values(small, "character_pattern_tail", 5, seed),
                             sample_cluster_values(small, "character_pattern", 5, seed))

    def test_pooled_prompt_logs_the_exact_values_once(self):
        borough, citywide = "borough.csv", "citywide.csv"
        columns = [(borough, "GRADE"), (citywide, "GRADE"), (citywide, "AVERAGE CLASS SIZE")]
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "Grade"}'))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / borough).write_text("GRADE\nK\nGrade 1\nGrade 2\n", encoding="utf-8")
            (folder / citywide).write_text("GRADE,AVERAGE CLASS SIZE\nPK,20\nGrade 3,21\nGrade 4,22\n", encoding="utf-8")
            target = folder / "logs_ctd.jsonl"
            with (patch("llm_inference.get_client"), patch("llm_inference.request_completion", return_value=response)):
                cluster_type_annotation(str(folder), columns, log_path=str(target), api="ollama",
                                        whole_cluster=False, text_ctd_sampling_type="length",
                                        text_ctd_sampling_scope="cluster", text_ctd_sample_budget=5,
                                        ctd_sampling_seed=21)
            record = json.loads(target.read_text(encoding="utf-8"))
        [group] = record["ctd_sampling"]["columns"]
        line = next(line for line in record["prompt"].splitlines() if line.startswith("Sample Text Values: "))
        self.assertEqual(json.loads(line.removeprefix("Sample Text Values: ")), group["values"])
        self.assertEqual(group["count"], 5)
        self.assertEqual(len(group["columns"]), 2)
        self.assertEqual(record["prompt"].count("Sample Text Values: "), 1)
        self.assertEqual(record["prompt"].count("\nSample Values: "), 1)


if __name__ == "__main__":
    unittest.main()
