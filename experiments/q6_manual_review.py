"""Task 6 manual review: compute human-verified precision, recall, F1, and failure categories."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Stratified 8-column sample from NYC-E pilot (Borough_Summary)
# Each entry lists ground-truth semantic types and human-judged TP/FP/FN/Redundant for:
#   - original_length
#   - character_pattern_b10_s42
STRATIFIED_SAMPLE = [
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "GRADE",
        "stratum": "Mixed-type textual (numeric codes + '0K' + '0K-09' + 'MS Core')",
        "ground_truth": ["Grade Level", "School Grade"],
        "length": {
            "preds": ["Grade", "Course Level", "Age Group", "Program Type"],
            "tp": ["Grade"],
            "fp": ["Course Level", "Age Group", "Program Type"],
            "fn": [],
            "redundant": ["Course Level (overlaps Grade; wrong for K-9 codes)"],
        },
        "charpat": {
            "preds": ["Grade", "AgeRange", "CourseLevel", "ProgramType"],
            "tp": ["Grade"],
            "fp": ["AgeRange", "CourseLevel", "ProgramType"],
            "fn": [],
            "redundant": ["CourseLevel (overlaps Grade)"],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "CORE COURSE (MS CORE and 9-12 ONLY)",
        "stratum": "Multi-value textual (25 course names)",
        "ground_truth": ["Course Name", "Academic Course"],
        "length": {
            "preds": ["Course Level", "Program Type"],
            "tp": [],
            "fp": ["Course Level", "Program Type"],
            "fn": ["Course Name"],
            "redundant": [],
        },
        "charpat": {
            "preds": ["CourseLevel"],
            "tp": [],
            "fp": ["CourseLevel"],
            "fn": ["Course Name"],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "SERVICE CATEGORY(K-9* ONLY)",
        "stratum": "Structured code textual (ratio codes: 12:1, 12:1:1, 6:1:1)",
        "ground_truth": ["Student-Teacher Ratio", "Special Education Service Ratio"],
        "length": {
            "preds": ["Program Type"],
            "tp": [],
            "fp": ["Program Type"],
            "fn": ["Student-Teacher Ratio"],
            "redundant": [],
        },
        "charpat": {
            "preds": ["Grade", "CourseLevel"],
            "tp": [],
            "fp": ["Grade", "CourseLevel"],
            "fn": ["Student-Teacher Ratio"],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "PROGRAM TYPE",
        "stratum": "Abbreviated categorical textual (GEN ED, CTT, G&T, SPEC ED)",
        "ground_truth": ["Program Type", "Instructional Program Type"],
        "length": {
            "preds": ["Program Type"],
            "tp": ["Program Type"],
            "fp": [],
            "fn": [],
            "redundant": [],
        },
        "charpat": {
            "preds": ["ProgramType"],
            "tp": ["ProgramType"],
            "fp": [],
            "fn": [],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "CORE SUBJECT (MS CORE and 9-12 ONLY)",
        "stratum": "Categorical textual (ENGLISH, MATH, SCIENCE, SOCIAL STUDIES)",
        "ground_truth": ["Academic Subject", "Subject"],
        "length": {
            "preds": ["Course Level"],
            "tp": [],
            "fp": ["Course Level"],
            "fn": ["Academic Subject"],
            "redundant": [],
        },
        "charpat": {
            "preds": ["CourseLevel"],
            "tp": [],
            "fp": ["CourseLevel"],
            "fn": ["Academic Subject"],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "BOROUGH",
        "stratum": "Singleton textual (appears in 1 table only; unclustered)",
        "ground_truth": ["NYC Borough", "Borough"],
        "length": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["NYC Borough"],
            "redundant": [],
        },
        "charpat": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["NYC Borough"],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "NUMBER OF STUDENTS / SEATS FILLED",
        "stratum": "Numerical count (integers 17–18,658+)",
        "ground_truth": ["Student Count", "Enrollment Count"],
        "length": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["Student Count"],
            "redundant": [],
        },
        "charpat": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["Student Count"],
            "redundant": [],
        },
    },
    {
        "table": "2010-2011_Class_Size_-_Borough_Summary.csv",
        "column": "AVERAGE CLASS SIZE",
        "stratum": "Numerical continuous (floats e.g. 18.6–24.8)",
        "ground_truth": ["Average Class Size", "Class Size"],
        "length": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["Average Class Size"],
            "redundant": [],
        },
        "charpat": {
            "preds": [],
            "tp": [],
            "fp": [],
            "fn": ["Average Class Size"],
            "redundant": [],
        },
    },
]


def compute_metrics(method_key: str) -> dict:
    """Compute micro precision, recall, F1, and hit rate over the stratified sample."""
    tp = sum(len(row[method_key]["tp"]) for row in STRATIFIED_SAMPLE)
    fp = sum(len(row[method_key]["fp"]) for row in STRATIFIED_SAMPLE)
    fn = sum(len(row[method_key]["fn"]) for row in STRATIFIED_SAMPLE)
    hits = sum(1 for row in STRATIFIED_SAMPLE if row[method_key]["tp"])
    annotated = sum(1 for row in STRATIFIED_SAMPLE if row[method_key]["preds"])
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "columns_reviewed": len(STRATIFIED_SAMPLE),
        "columns_annotated": annotated,
        "columns_with_hit": hits,
        "hit_rate": round(hits / len(STRATIFIED_SAMPLE), 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def main():
    summary = {
        "original_length": compute_metrics("length"),
        "character_pattern_b10_s42": compute_metrics("charpat"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
