"""Register and execute paired V10.1 workbench quality trials on one GPU."""

import argparse
import asyncio
import signal
from pathlib import Path

from analyze_v10_retail import inspect
from gpu_monitor import monitor
from retail_history import write_json
from retail_replay import DATABASE
from run_v10_retail import CONFIG, CONCURRENCY, FAMILIES, execute, read, summarize
from run_v5_phase import interrupt
from run_v5_suffix import arguments
from v5_engine import engine, environment, resources, verify_model
from v6_phase_benchmark import ENGINE_ENV, MODEL, ROOT, file_sha

from agentserve.config import Settings


ARMS = {"baseline": False, "candidate": True}
DEVELOPMENT_FAMILIES = {"source_after_gap", "calendar_boundary", "explicit_country", "protected_shape"}


def fingerprint(args, frozen, workload, *, manifest_name="workloads.json"):
    scripts = Path(__file__).parent
    paths = (*sorted((ROOT / "src/agentserve").rglob("*.py")), CONFIG,
             *(scripts / name for name in ("run_v101_retail.py", "run_v10_retail.py", "analyze_v10_retail.py",
                                            "v10_retail_cases.py", "retail_replay.py", "v5_engine.py",
                                            "v5_phase_evidence.py", "run_v5_suffix.py", "gpu_monitor.py",
                                            "memory_resources.py", "http_server.py", "v6_phase_benchmark.py",
                                            "retail_history.py", "v101_retail_cases.py")))
    extension, = args.arctic_site.glob("arctic_inference/suffix_decoding/_C.cpython-311-*.so")
    return {"programs_sha256": {p.relative_to(ROOT).as_posix(): file_sha(p) for p in paths},
            "workloads_sha256": file_sha(args.frozen / manifest_name), "cases_sha256": file_sha(workload),
            "warmup_sha256": frozen["warmup_sha256"], "database_sha256": file_sha(args.database),
            "schema_sha256": file_sha(args.schema), "model": verify_model(args.model_dir),
            "environment": environment(args.vllm_python), "gpu_uuid": args.gpu_uuid,
            "arctic_extension_sha256": file_sha(extension), "engine_args": arguments("suffix-global"),
            "engine_env": ENGINE_ENV}


def register(args):
    frozen = read(args.frozen / "workloads.json")
    workload = args.frozen / f"{args.phase}.json"
    fingerprints = fingerprint(args, frozen, workload)
    for key in ("database_sha256", "schema_sha256", "warmup_sha256"):
        if fingerprints[key] != frozen[key]:
            raise ValueError(f"Frozen {key} changed")
    if fingerprints["cases_sha256"] != frozen["splits"][args.phase]["sha256"]:
        raise ValueError("Frozen dialog or independent reference changed")
    warmup_path = args.frozen / "warmup.json"
    if file_sha(warmup_path) != frozen["warmup_sha256"]:
        raise ValueError("Frozen warmup changed")
    members = read(workload)
    if args.phase == "holdout":
        development = read(args.development / "comparison.json")
        if not development["quality_gate"]:
            raise ValueError("The development candidate has not met the quality gate")
        previous = read(args.development / "registration.json")
        if (previous["identity"]["programs_sha256"] != fingerprints["programs_sha256"]
                or previous["normalize_metadata"] != args.normalize_metadata):
            raise ValueError("Candidate code differs from the development run")
        groups = (members[::2], members[1::2])
        order = (list(ARMS), list(reversed(ARMS)))
    else:
        families = DEVELOPMENT_FAMILIES | {"change_metric"} if args.normalize_metadata else DEVELOPMENT_FAMILIES
        groups = ([s for s in members if s["family"] in families],)
        order = (list(ARMS),)
    review_ids = [s["turns"][-1]["id"] for family in FAMILIES
                  for s in [item for item in members if item["family"] == family][:2]]
    plan = {"run_id": args.output.parent.name, "phase": args.phase,
            "identity": fingerprints, "arm_setting": {"retail_followup": ARMS},
            "blocks": [{"sessions": [s["id"] for s in group], "arm_order": arms}
                       for group, arms in zip(groups, order, strict=True)],
            "review_ids": review_ids, "concurrency": CONCURRENCY, "warmup_per_arm_block": 1,
            "normalize_metadata": args.normalize_metadata,
            "cache": {"prefix": False, "suffix": "fresh engine per arm block, global across requests within block"},
            "gates": {"new_failed_rounds": 0, "out_of_scope_recoveries": 0, "source_mismatches": 0,
                      "min_net_passes": 1, "complete_sessions_decrease": 0, "linked_committed_model_steps": "all"},
            "latency": "descriptive only, no timing claim on a quality-only matrix without repeated same-arm blocks",
            "failure": "retain incomplete denominator on service failures and reject unverified trial"}
    args.output.mkdir()
    write_json(args.output / "registration.json", plan)
    return plan, groups, read(warmup_path)


def measure(args, plan, directory, sessions, warmup, arm, *, workload_window=None):
    config = read(CONFIG)
    retail = config["databases"][DATABASE]
    retail.update(path=str(args.database), schema_path=str(args.schema))
    config.update(databases={DATABASE: retail}, state_database=str(directory / "tasks.sqlite"),
                  serving_profile=None, model=MODEL, knowledge=None, metric=None, analysis_enabled=False,
                  task_concurrency=CONCURRENCY, llm_concurrency=CONCURRENCY, retail_followup=ARMS[arm])
    config["memory"]["optimization"] = "projected_history"
    directory.mkdir()
    with monitor(directory), resources(directory, args.vllm_python, args.model_dir, args.embedding_dir) as resource, engine(
        directory, "suffix-global", args.model_dir, args.vllm_python, args.gpu_uuid,
        server_args=plan["identity"]["engine_args"], extra_env={"PYTHONPATH": str(args.arctic_site)},
    ) as endpoint:
        config["base_url"], config["memory"]["resources_url"] = endpoint, resource
        write_json(directory / "app.json", config)
        capture = workload_window(endpoint, directory) if workload_window else None
        rows, trace = asyncio.run(execute(Settings.model_validate(config), sessions, warmup, directory,
                                          normalize_metadata=plan["normalize_metadata"],
                                          workload_window=capture))
    write_json(directory / "trace.json", trace)
    write_json(directory / "fields.json", inspect(rows))
    calls = read(directory / "model-http.json")
    usages = [call["usage"] for call in calls if call.get("usage")]
    result = summarize(rows, trace)
    result["http_usage"] = {"known": len(usages), "unknown": len(calls) - len(usages),
                            "prompt": sum(usage["prompt_tokens"] for usage in usages),
                            "completion": sum(usage["completion_tokens"] for usage in usages)}
    write_json(directory / "receipt.json", result)
    return rows, result


def compare(runs):
    left, right = (runs[arm]["rows"] for arm in ARMS)
    if left.keys() != right.keys():
        raise ValueError("Every registered turn must be present once in each arm")
    fixes = [case for case in left if not left[case]["correct"] and right[case]["correct"]]
    regressions = [case for case in left if left[case]["correct"] and not right[case]["correct"]]
    recoveries = {case: row["recovered"] for case, row in right.items() if row["recovered"] is not None}
    metric_changes = {case: row["metric_changed"] for case, row in right.items() if row["metric_changed"] is not None}
    scope_violations = [case for case in recoveries if right[case]["family"] != "source_after_gap"]
    mismatches = [case for case, recovery in recoveries.items()
                  if recovery["source_turn"] != right[case]["expected_source"]]
    for case, change in metric_changes.items():
        if right[case]["family"] != "change_metric":
            scope_violations.append(case)
        if change["source_turn"] != right[case]["expected_source"]:
            mismatches.append(case)
    metrics = {}
    complete = {}
    for arm, run in runs.items():
        rows, blocks = run["rows"], run["blocks"]
        failed_sessions = {row["session"] for row in rows.values() if not row["correct"]}
        complete[arm] = len({row["session"] for row in rows.values()} - failed_sessions)
        metrics[arm] = {"turns": len(rows), "passed": sum(r["correct"] for r in rows.values()),
                        "complete_sessions": complete[arm], "sessions": len({r["session"] for r in rows.values()}),
                        "http_usage": {key: sum(b["http_usage"][key] for b in blocks)
                                       for key in ("known", "unknown", "prompt", "completion")},
                        "real_attempts": sum(b["model"]["model_attempts"] for b in blocks),
                        "model_steps": sum(b["model"]["committed_model_steps"] for b in blocks),
                        "linked_steps": sum(b["model"]["linked_steps"] for b in blocks),
                        "blocks": [{k: v for k, v in block.items() if k != "failures"} for block in blocks]}
    linked = all(m["model_steps"] == m["linked_steps"] and m["real_attempts"] > 0 for m in metrics.values())
    gate = bool(fixes) and not (regressions or scope_violations or mismatches) and linked
    return {"metrics": metrics, "fixed": fixes, "regressed": regressions,
            "out_of_scope_recoveries": scope_violations, "source_mismatches": mismatches,
            "recovered": recoveries, "metric_changes": metric_changes,
            "quality_gate": gate and complete["candidate"] >= complete["baseline"]}


def run(args):
    plan, groups, warmup = register(args)
    runs = {arm: {"rows": {}, "blocks": []} for arm in ARMS}
    for number, (block, sessions) in enumerate(zip(plan["blocks"], groups, strict=True), 1):
        for arm in block["arm_order"]:
            print(f"block={number} arm={arm} sessions={len(sessions)}", flush=True)
            rows, summary = measure(args, plan, args.output / f"block-{number}-{arm}", sessions, warmup, arm)
            expected = {turn["id"] for session in sessions for turn in session["turns"]}
            if rows.keys() != expected or rows.keys() & runs[arm]["rows"].keys():
                raise ValueError("Duplicate or missing trial turns")
            if file_sha(args.database) != plan["identity"]["database_sha256"]:
                raise ValueError("Read-only query database changed during trial")
            runs[arm]["rows"].update(rows)
            runs[arm]["blocks"].append(summary)
    report = compare(runs)
    write_json(args.output / "comparison.json", report)
    print({"metrics": {arm: (m["passed"], m["turns"]) for arm, m in report["metrics"].items()},
           "fixed": report["fixed"], "regressed": report["regressed"], "quality_gate": report["quality_gate"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "holdout"))
    parser.add_argument("output", type=Path)
    for name in ("frozen", "database", "schema", "model-dir", "embedding-dir", "arctic-site"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--development", type=Path, help="Completed paired development run for a holdout trial")
    parser.add_argument("--normalize-metadata", action="store_true",
                        help="Freeze clock and opaque IDs in paired requests without changing business content")
    args = parser.parse_args()
    if args.phase == "holdout" and not args.development:
        parser.error("--development is required for the holdout trial")
    signal.signal(signal.SIGTERM, interrupt)
    run(args)


if __name__ == "__main__":
    main()
