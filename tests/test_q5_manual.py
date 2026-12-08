import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from q5_manual import evaluate_manual, metric_rows, score_column


REVIEW_DIRECTORY = Path(__file__).resolve().parents[1] / "q6_review"


def row(method, predicted, judgments, dataset="NYC-E"):
    return {"dataset": dataset, "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
            "column": "GRADE", "kind": "textual", "method": method,
            "labels_json": json.dumps(predicted), "judgments_json": json.dumps(judgments)}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class ManualEvaluationTest(unittest.TestCase):
    review = {"gold": {"grade level"}, "aliases": {"grade": "grade level"},
              "reject": {"course level"}, "complete": True, "stratum": "textual", "source": "test"}

    def test_aliases_count_as_one_concept_and_agreement_uses_raw_pairs(self):
        prediction = row("method", ["grade", "grade level", "course level"],
                         {"grade": True, "grade level": True, "course level": True})
        score = score_column(prediction, self.review)
        metrics = next(metric_rows([score]))
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 1, 0))
        self.assertEqual(metrics["manual_precision"], 0.5)
        self.assertEqual(metrics["manual_recall"], 1.0)
        self.assertEqual(metrics["manual_f1"], 2 / 3)
        self.assertEqual(metrics["manual_hit_rate"], 1.0)
        self.assertEqual(metrics["human_llm_agreement"], 2 / 3)

    def test_pending_prediction_is_neither_false_positive_nor_false_negative(self):
        prediction = row("method", ["school placement"], {"school placement": True})
        score = score_column(prediction, self.review)
        metrics = next(metric_rows([score]))
        self.assertEqual((score["tp"], score["fp"], score["fn"], score["unjudged_predictions"]), (0, 0, 0, 1))
        self.assertEqual(json.loads(score["unresolved_gold_json"]), ["grade level"])
        for metric in ("manual_precision", "manual_recall", "manual_f1", "manual_hit_rate", "human_llm_agreement"):
            self.assertIsNone(metrics[metric])

    def test_unannotated_column_is_a_real_miss(self):
        prediction = row("method", [], {})
        score = score_column(prediction, self.review)
        metrics = next(metric_rows([score]))
        self.assertEqual(score["fn"], 1)
        self.assertIsNone(metrics["manual_precision"])
        self.assertEqual(metrics["manual_recall"], 0.0)
        self.assertEqual(metrics["manual_f1"], 0.0)
        self.assertEqual(metrics["manual_hit_rate"], 0.0)

    def test_incomplete_gold_has_no_exhaustive_recall(self):
        prediction = row("method", ["grade"], {"grade": None})
        score = score_column(prediction, {**self.review, "complete": False})
        metrics = next(metric_rows([score]))
        self.assertEqual(metrics["manual_precision"], 1.0)
        self.assertEqual(metrics["manual_hit_rate"], 1.0)
        self.assertIsNone(metrics["manual_recall"])
        self.assertIsNone(metrics["manual_f1"])
        self.assertIsNone(metrics["human_llm_agreement"])

    def test_shared_agreement_and_pending_are_counted_once_across_methods(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            predictions = [row(method, ["grade", "unknown"], {"grade": False, "unknown": True})
                           for method in ("length", "random")]
            summary = evaluate_manual(REVIEW_DIRECTORY, predictions, output)
            self.assertEqual(summary["reviewed_input_columns"], 8)
            self.assertEqual(summary["reviewed_target_columns"], 1)
            self.assertEqual(summary["reviewed_method_column_rows"], 2)
            self.assertEqual(summary["agreement"]["human_accept_llm_reject"], 1)
            self.assertEqual(summary["agreement"]["judged_pairs"], 1)
            pending, = csv_rows(output / "manual_pending.csv")
            self.assertEqual(pending["label"], "unknown")
            self.assertEqual(json.loads(pending["methods_json"]), ["length", "random"])

    def test_unrelated_dataset_writes_header_only_outputs(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            summary = evaluate_manual(REVIEW_DIRECTORY, [row("method", [], {}, "unrelated")], output)
            self.assertEqual(summary["reviewed_target_columns"], 0)
            self.assertEqual(summary["datasets_without_human_review"], ["unrelated"])
            self.assertEqual(summary["unreviewed_target_columns_by_dataset"], {"unrelated": 1})
            self.assertIsNone(summary["agreement"])
            self.assertEqual(len(list(output.glob("*.csv"))), 4)
            for path in output.glob("*.csv"):
                self.assertEqual(csv_rows(path), [])
                self.assertTrue(path.read_text(encoding="utf-8-sig").strip())


if __name__ == "__main__":
    unittest.main()
