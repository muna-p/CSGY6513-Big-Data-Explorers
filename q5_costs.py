"""Read measured costs from StraTyper run artifacts."""

import json
import math
from pathlib import Path
import re

import yaml


PHASES = ("prediction_pipeline", "ctd", "ccta", "historical_judge")
Q4_PIPELINE = "pipeline_with_historical_judge"
WRAPPER_SECONDS = re.compile(r"^Exit 0 after (\d+(?:\.\d+)?) s\. ", re.MULTILINE)
TOKEN_TOTAL = re.compile(r"^Total (CTD|CCTA) (input|output) tokens: (\d+)$", re.MULTILINE)
PREDICTION_WRAPPER = re.compile(r"^(baseline|prediction|random|length|character_pattern)_\d{8}-\d{6}\.log$")
CTD_PROGRESS = re.compile(r"^[1-9]\d*it \[", re.MULTILINE)
EMBEDDING_STATES = re.compile(r"^Embedding cache: names=(built|reused), text=(built|reused), numerical=(built|reused)$",
                              re.MULTILINE)


def wrapper_measurements(logs):
    for path in logs:
        contents = path.read_text(encoding="utf-8-sig", errors="replace")
        elapsed = WRAPPER_SECONDS.search(contents)
        if elapsed:
            yield path, float(elapsed[1]), contents


def prediction_measurement(measurements, has_logged_ctd):
    producers = []
    for log, elapsed, contents in measurements:
        _, _, stage = contents.partition("Starting Semantic Type Discovery...")
        ctd = stage.partition("Semantic Type Discovery Completed.")[0]
        if CTD_PROGRESS.search(ctd):
            producers.append((log, elapsed, contents))
    if len(producers) == 1:
        return producers[0]
    if len(measurements) == 1 and not has_logged_ctd:
        return measurements[0]
    return None


def logged_records(logs):
    if not logs:
        return None, "no call logs supplied"
    records = []
    for path in logs:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return None, f"malformed call log: {path.name}"
                if not isinstance(record, dict):
                    return None, f"malformed call log: {path.name}"
                records.append(record)
    return records, ", ".join(path.name for path in logs)


def sampled_values(records, source):
    sampling = [record["ctd_sampling"] for record in records if record.get("ctd_sampling")]
    if not sampling:
        return {"sample_source": f"{source} (no structured text samples)"}
    units = {unit for item in sampling for unit in ("cluster", "column") if f"budget_per_{unit}" in item}
    profiles = {(unit, item.get("method"), item.get("seed"), item[f"budget_per_{unit}"])
                for item in sampling for unit in units if f"budget_per_{unit}" in item}
    groups = [group for item in sampling for group in item["columns"]]
    counts = [len(group["values"]) for group in groups]
    representatives = [len(group["typed_representatives"]) for group in groups
                       if "typed_representatives" in group]
    if len(sampling) < len(records):
        source += f" (structured text samples for {len(sampling)} of {len(records)} logged calls)"
    return dict(sample_unit=next(iter(units)) if len(units) == 1 else None,
                observed_sampling_profiles_json=json.dumps(sorted(profiles, key=str)),
                observed_sample_call_count=len(sampling), observed_sample_group_count=len(groups),
                observed_sample_values=sum(counts), observed_sample_min=min(counts, default=None),
                observed_sample_max=max(counts, default=None), observed_sample_counts_json=json.dumps(counts),
                observed_known_representatives=sum(representatives) if len(representatives) == len(counts) else None,
                sample_source=source)


def cost_row(method, phase):
    return dict(method=method, phase=phase, elapsed_seconds=None, input_tokens=None, output_tokens=None,
                total_tokens=None, llm_calls=None, time_source="not recorded", token_source="not recorded",
                call_source="not recorded", embedding_cache_status=None, embedding_cache_source="not recorded",
                excluded_wrapper_logs_json=None, sample_unit=None, observed_sample_call_count=None,
                observed_sample_group_count=None, observed_sample_values=None, observed_sample_min=None,
                observed_sample_max=None, observed_sample_counts_json=None, observed_known_representatives=None,
                observed_sampling_profiles_json=None,
                sample_source="not recorded")


def q4_pipeline_cost(method, run_dir, path):
    if not path.is_file():
        return None
    variants = json.loads(path.read_text(encoding="utf-8-sig"))
    matches = [entry for entry in variants if entry["name"] == run_dir.name]
    if len(matches) != 1:
        return None
    elapsed = matches[0].get("elapsed_s")
    if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        return None
    row = cost_row(method, Q4_PIPELINE)
    row.update(elapsed_seconds=elapsed,
               time_source=f"{path} ({run_dir.name}.elapsed_s; includes historical judge and setup)")
    return row


def apply_measured_costs(rows, path):
    if not path.is_file():
        return
    measurements = json.loads(path.read_text(encoding="utf-8-sig"))
    for phase, values in measurements.items():
        row = rows[phase]
        for metric, source in (
            ("elapsed_seconds", "time_source"), ("input_tokens", "token_source"),
            ("output_tokens", "token_source"), ("llm_calls", "call_source"),
        ):
            value = values.get(metric)
            if value is None:
                continue
            allowed_types = (int, float) if metric == "elapsed_seconds" else (int,)
            if type(value) not in allowed_types or value < 0 or not math.isfinite(value):
                raise ValueError(f"Invalid measurement in {path}: {phase}.{metric}")
            row[metric] = value
            row[source] = path.name
        supplied_tokens = [values.get(key) is not None for key in ("input_tokens", "output_tokens")]
        if supplied_tokens.count(True) == 1:
            raise ValueError(f"Supply both token counts in {path}: {phase}")
        if phase == "prediction_pipeline" and (cache_state := values.get("embedding_cache_status")) is not None:
            if cache_state not in ("built", "reused", "partially_built"):
                raise ValueError(f"Invalid embedding cache state in {path}: {cache_state}")
            row.update(embedding_cache_status=cache_state, embedding_cache_source=path.name)


def method_costs(method: str, run_dir: Path, config_path: Path | None = None,
                 *, pipeline_summary_path: Path | None = None) -> list[dict]:
    """Collect known costs, retaining blank fields for unavailable measurements."""
    rows = {phase: cost_row(method, phase) for phase in PHASES}

    config_path = config_path or run_dir / "pilot_config.yaml"
    config = (yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}) if config_path.is_file() else {}
    ctd_logs = sorted(run_dir.glob("logs_ctd.jsonl"))
    ccta_logs = sorted(run_dir.glob("logs_*ccta.jsonl"))
    judge_logs = sorted(run_dir.glob("logs_judge.jsonl"))
    for phase, logs in (("ctd", ctd_logs), ("ccta", ccta_logs), ("historical_judge", judge_logs)):
        entries, source = logged_records(logs)
        rows[phase].update(llm_calls=len(entries) if entries is not None else None, call_source=source)
        if phase == "ctd" and entries is not None:
            rows[phase].update(sampled_values(entries, source))

    prediction = rows["prediction_pipeline"]
    measurements = list(wrapper_measurements(path for path in sorted(run_dir.glob("*.log"))
                                            if PREDICTION_WRAPPER.fullmatch(path.name)))
    producer = prediction_measurement(measurements, bool(ctd_logs))
    if producer:
        log, elapsed, contents = producer
        prediction.update(elapsed_seconds=elapsed, time_source=f"{log.name} (prediction wrapper, including setup)")
        excluded = [{"log": other_log.name, "elapsed_seconds": other_seconds, "reason": "no CTD execution observed"}
                    for other_log, other_seconds, _ in measurements if other_log != log]
        if excluded:
            prediction["time_source"] += "; only successful wrapper with recorded CTD execution"
            prediction["excluded_wrapper_logs_json"] = json.dumps(excluded)
        name_build = "Reading column names:" in contents
        value_build = "Computing embeddings:" in contents
        reported = EMBEDDING_STATES.search(contents)
        if reported:
            states = set(reported.groups())
            prediction["embedding_cache_status"] = states.pop() if len(states) == 1 else "partially_built"
            prediction["embedding_cache_source"] = f"{log.name} ({reported.group(0)})"
        elif name_build or value_build:
            prediction["embedding_cache_status"] = "built" if name_build and value_build else "partially_built"
            prediction["embedding_cache_source"] = f"{log.name} (embedding computation progress)"
        elif config.get("embedding_path") and "--print" in contents.partition("\n")[0]:
            prediction["embedding_cache_status"] = "reused"
            prediction["embedding_cache_source"] = f"{config_path.name} (embedding_path); {log.name} (no build progress)"
    elif measurements:
        prediction["time_source"] = "prediction-producing execution not identified; " + ", ".join(log.name for log, _, _ in measurements)

    judge = rows["historical_judge"]
    judge_measurements = list(wrapper_measurements(sorted(run_dir.glob("judge_*.log"))))
    if producer and len(judge_measurements) > 1:
        stamp = producer[0].stem.rsplit("_", 1)[-1]
        judge_measurements = [(path, seconds, contents) for path, seconds, contents in judge_measurements
                              if path.stem == f"judge_{stamp}"]
    if len(judge_measurements) == 1:
        path, seconds, _ = judge_measurements[0]
        judge.update(elapsed_seconds=seconds, time_source=f"{path.name} (evaluation wrapper, including setup)")
    elif judge_measurements:
        judge["time_source"] = "multiple successful evaluation wrappers"

    token_usage = run_dir / "token_usage.txt"
    if token_usage.is_file():
        for phase, direction, total in TOKEN_TOTAL.findall(token_usage.read_text(encoding="utf-8-sig")):
            row = rows[phase.lower()]
            row[f"{direction}_tokens"] = int(total)
            row["token_source"] = token_usage.name

    refinement = config.get("ccta_refinement", False) if config_path.is_file() else None
    refinement_log = run_dir / "logs_stage_1_refinement_ccta.jsonl"
    ccta = rows["ccta"]
    # Upstream discards token usage for CCTA refinement calls.
    if ccta["token_source"] == token_usage.name and (refinement_log.is_file() or refinement is not False):
        ccta["input_tokens"] = ccta["output_tokens"] = None
        ccta["token_source"] = "CCTA refinement token usage unverified"
    elif not ccta_logs and ccta["input_tokens"] == ccta["output_tokens"] == 0:
        ccta["llm_calls"] = 0
        ccta["call_source"] = f"{token_usage.name} (zero tokens; refinement disabled)"

    q4_path = pipeline_summary_path or run_dir.parent / "pipeline_summary.json"
    q4_cost = q4_pipeline_cost(method, run_dir, q4_path)
    if q4_cost:
        rows[Q4_PIPELINE] = q4_cost
    measured_path = run_dir / "phase_costs.json"
    apply_measured_costs(rows, measured_path)
    for field, source in (("input_tokens", "token_source"), ("output_tokens", "token_source"),
                          ("llm_calls", "call_source")):
        ctd_value, ccta_value = rows["ctd"][field], rows["ccta"][field]
        if prediction[field] is None and ctd_value is not None and ccta_value is not None:
            prediction[field] = ctd_value + ccta_value
            prediction[source] = f"CTD + CCTA ({rows['ctd'][source]}; {rows['ccta'][source]})"
    for row in rows.values():
        if row["input_tokens"] is not None and row["output_tokens"] is not None:
            row["total_tokens"] = row["input_tokens"] + row["output_tokens"]
    return list(rows.values())
