"""Frozen R0/R3 comparison through Task API and one real 4090 Qwen engine."""

import argparse
import asyncio
import json
import os
import shutil
import signal
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from agentserve.api.app import create_app
from agentserve.config import Settings
from agentserve.llm.client import SQL_TOOLS
from agentserve.workloads.memory_v9 import long_histories
from gpu_monitor import monitor, snapshot
from http_server import http_server
from run_v5_suffix import arguments
from run_v21 import run_sessions
from run_v22 import audit as audit_suite
from v5_engine import engine, environment, resources, verify_model
from v5_phase_evidence import ModelTrace, digest_json
from v6_phase_benchmark import ENGINE_ENV, MODEL, ROOT, file_sha


ARMS = {"R0": "legacy", "R3": "projected_history"}
INSTANCES = ("primary", "catalogue", "grouping", "conditions")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TaskModelTrace(ModelTrace):
    async def handle_async_request(self, request):
        index = len(self.calls)
        try:
            return await super().handle_async_request(request)
        finally:
            with Path(os.environ["V9_MODEL_TRACE"]).open("a", encoding="utf-8") as trace:
                trace.write(json.dumps(self.calls[index], ensure_ascii=False) + "\n")


def traced_app():
    return create_app(model_transport=TaskModelTrace(), web_mode="")


def inputs(args):
    source = ROOT / "src/agentserve"
    scripts = Path(__file__).parent
    relevant = ("run_v9_memory.py", "run_v21.py", "run_v22.py", "v5_engine.py", "run_v5_suffix.py",
                "http_server.py", "gpu_monitor.py", "memory_resources.py", "v5_phase_evidence.py",
                "v6_phase_benchmark.py")
    extension, = args.arctic_site.glob("arctic_inference/suffix_decoding/_C.cpython-311-*.so")
    identity = {
        "source_sha256": {p.relative_to(ROOT).as_posix(): file_sha(p) for p in (
            *sorted(source.rglob("*.py")), *(scripts / name for name in relevant),
            ROOT / "configs/app.v8.json", args.schema,
        )},
        "data_sha256": {p.name: file_sha(p) for p in sorted(args.data.iterdir()) if p.is_file()},
        "model_snapshot": verify_model(args.model_dir),
        "engine_args": arguments("suffix-global"), "engine_env": ENGINE_ENV,
        "arctic_extension_sha256": file_sha(extension), "environment": environment(args.vllm_python),
        "gpu_uuid": args.gpu_uuid,
    }
    if args.shared_gpu:
        identity["shared_min_free_mib"] = 32000
    return identity


def freeze(args):
    args.data.mkdir(parents=True, exist_ok=False)
    historical = read(args.historical / "questions.json")
    if args.stage == "pilot":
        historical = historical[:3]
    labels = read(args.historical / "gold.json")
    labels = {turn["id"]: labels[turn["id"]] for conv in historical for turn in conv["turns"]}
    extended, new_labels = long_histories(args.stage == "pilot")
    write(args.data / "questions.json", historical + extended)
    write(args.data / "gold.json", {**labels, **new_labels})
    for name in INSTANCES:
        shutil.copyfile(args.historical / f"{name}.sqlite", args.data / f"{name}.sqlite")
    groups = {"current": historical + extended}
    previous_labels = {}
    if args.previous_v22:
        previous = read(args.previous_v22 / "questions.json")
        previous_labels = read(args.previous_v22 / "gold.json")
        assert not previous_labels.keys() & (labels.keys() | new_labels.keys())
        write(args.data / "v22-questions.json", previous)
        write(args.data / "v22-gold.json", previous_labels)
        for name in INSTANCES:
            shutil.copyfile(args.previous_v22 / f"{name}.sqlite", args.data / f"v22-{name}.sqlite")
        groups["v22"] = previous
    plan = {
        "stage": args.stage, "arms": ARMS, "historical_turns": len(labels), "long_turns": len(new_labels),
        "previous_v22_turns": len(previous_labels),
        "blocks": [
            {"arm_order": order, "groups": {name: [c["id"] for c in rows[index::2]] for name, rows in groups.items()}}
            for index, order in enumerate((["R0", "R3"], ["R3", "R0"]))
        ],
        "gates": {"new_reference_failures": 0, "new_workflow_regressions": 0,
                  "minimum_long_input_reduction": 0.15, "long_qualifier_retained": True},
        **inputs(args),
    }
    with args.registration.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"historical_turns": len(labels), "long_turns": len(new_labels),
                      "previous_v22_turns": len(previous_labels),
                      "registration_sha256": file_sha(args.registration)}), flush=True)


def order_settings(args, database, state, endpoint, resource, mode):
    config = read(ROOT / "configs/app.v8.json")
    order = config["databases"]["business_orders_v1"]
    order.update(path=str(database), schema_path=str(args.schema))
    # Both arms use the V8 order SQL/answer policies through the non-workbench API.
    config.update(databases={"business_orders_v1": order}, state_database=str(state),
                  base_url=endpoint, serving_profile=None, model=MODEL,
                  knowledge=None, metric=None, analysis_enabled=False)
    config["memory"].update(optimization=mode, resources_url=resource)
    return Settings.model_validate(config)


def model_input_digest(step):
    """Reproduce the fixed Qwen request envelope from a committed model step."""
    payload = {"model": MODEL, "messages": step["messages"], "temperature": 0,
               "max_tokens": step["max_tokens"]}
    if "json_schema" in step:
        schema = step["json_schema"]
        payload["response_format"] = (
            {"type": "json_schema", "json_schema": {"name": "memory", "strict": True, "schema": schema}}
            if schema else {"type": "json_object"}
        )
    else:
        payload["tools"] = SQL_TOOLS
        payload["tool_choice"] = ("none" if not step["query"] else "auto" if step.get("allow_clarify")
                                  else {"type": "function", "function": {"name": "execute_sql"}})
    return digest_json(payload)


def task_evidence(rows, verdicts, labels, path, group):
    trace_path = path / "model-http.jsonl"
    http = json_lines(trace_path) if trace_path.exists() else []
    matched = {r["request_id"]: r for r in http if "request_id" in r}
    assert len(matched) == sum("request_id" in r for r in http)
    journal_requests = set()
    missing = defaultdict(list)
    for row in rows:
        steps = {step["step_no"]: step["input"] for step in row["steps"]["steps"] if step["kind"] == "model"}
        for attempt in row["steps"]["attempts"]:
            if attempt["step_no"] in steps:
                if attempt["request_id"]:
                    journal_requests.add(attempt["request_id"])
                else:
                    missing[model_input_digest(steps[attempt["step_no"]])].append(attempt["attempt_id"])
    trace_only = defaultdict(list)
    for request, record in matched.items():
        if request not in journal_requests:
            trace_only[record["model_input_sha256"]].append(request)
    recovered = {ids[0]: trace_only[key][0] for key, ids in missing.items()
                 if len(ids) == 1 and len(trace_only[key]) == 1}
    seen = set()
    evidence = []
    verdicts = {r["id"]: r for r in verdicts}
    with closing(sqlite3.connect((path / "tasks.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for row in rows:
            case_id = row["id"]
            task = row["task"]
            report = task["report"] or {}
            verdict = verdicts[case_id]
            label = labels[case_id]
            steps = {step["step_no"]: step["input"] for step in row["steps"]["steps"]
                     if step["kind"] == "model"}
            attempts = []
            for attempt in row["steps"]["attempts"]:
                step = steps.get(attempt["step_no"])
                if step is None:
                    continue
                phase = step.get("purpose") or ("sql" if step["query"] else "answer")
                request = attempt["request_id"] or recovered.get(attempt["attempt_id"])
                usage = attempt["usage"]
                if request:
                    observed = matched[request]
                    if usage is not None:
                        assert all(usage[k] == observed["usage"][k]
                                   for k in ("prompt_tokens", "completion_tokens"))
                    elif attempt["attempt_id"] in recovered:
                        usage = observed["usage"]
                    seen.add(request)
                attempts.append({"phase": phase, "usage": usage, "request_id": request,
                                 "attribution": "exact_payload" if attempt["attempt_id"] in recovered else "journal"})
            payload = db.execute(
                "SELECT payload_json FROM events WHERE task_id=? "
                "AND type IN ('TASK_COMPLETED','TASK_FAILED') ORDER BY event_id DESC LIMIT 1",
                (task["task_id"],),
            ).fetchone()
            timing = json.loads(payload[0]).get("memory_timing", {}) if payload else {}
            long_target = label["bucket"].startswith("long_model_")
            retained = None
            if long_target:
                state = verdict["state_actual"]
                # Independent four-database evaluation checks result shape and the
                # metric. This column checks exact source and inherited filters.
                retained = all(
                    state.get(key) == value and verdict["state_operators"].get(key) == label["operators"][key]
                    for key, value in label["state"].items() if key not in {"metric", "outputs"}
                ) and (
                    verdict["state_source"] == f"turn:{label['source_turn']}" and
                    all(key not in state for key in label["removed"])
                )
            evidence.append({
                "case": case_id, "conversation": row["conversation"], "bucket": label["bucket"],
                "long_target": long_target,
                "cohort": "long" if "-long-" in case_id else "v22" if group == "v22" else "historical",
                "status": task["status"], "passed": verdict["passed"], "state_ok": verdict["state_ok"],
                "retained": retained, "route": verdict["route"], "activated": verdict["activated"],
                "state_source": verdict["state_source"], "state_actual": verdict["state_actual"],
                "state_operators": verdict["state_operators"], "sql": report.get("sql"),
                "answer_source": report.get("answer_source"), "jct_seconds": row["jct_seconds"],
                "error": (task.get("error") or {}).get("code"), "attempts": attempts,
                "history_json_bytes": sum(op.get("returned_json_bytes", 0) for op in timing.get("storage", [])
                                          if op["kind"] == "inputs"),
            })
    write(path / "model-attribution.json", {
        "http_responses_with_id": len(matched), "linked_responses": len(seen),
        "recovered_by_exact_payload": len(recovered), "unlinked_requests": sorted(matched.keys() - seen),
    })
    return evidence


def aggregate(rows):
    phases = defaultdict(lambda: Counter(attempts=0, unknown=0, input_tokens=0, output_tokens=0))
    for row in rows:
        for attempt in row["attempts"]:
            stage = phases[attempt["phase"]]
            stage["attempts"] += 1
            usage = attempt["usage"] or {}
            stage["unknown"] += any(usage.get(k) is None for k in ("prompt_tokens", "completion_tokens"))
            stage["input_tokens"] += usage.get("prompt_tokens") or 0
            stage["output_tokens"] += usage.get("completion_tokens") or 0
    passed = sum(r["passed"] for r in rows)
    known_tokens = sum(p["input_tokens"] + p["output_tokens"] for p in phases.values())
    return {"n": len(rows), "passed": passed, "state_ok": sum(r["state_ok"] is True for r in rows),
            "long_targets_with_expected_binding": sum(r["retained"] is True for r in rows),
            "unknown_attempts": sum(p["unknown"] for p in phases.values()),
            "known_input_tokens": sum(p["input_tokens"] for p in phases.values()),
            "known_tokens_per_pass": known_tokens / passed if passed else None,
            "history_json_bytes": sum(r["history_json_bytes"] for r in rows), "phase": dict(phases)}


def compare(all_rows):
    left, right = ({r["case"]: r for r in all_rows[arm]} for arm in ARMS)
    assert left.keys() == right.keys()
    reports = {}
    for arm, rows in all_rows.items():
        reports[arm] = {"all": aggregate(rows), "history": aggregate([r for r in rows if r["cohort"] == "historical"]),
                        "v22": aggregate([r for r in rows if r["cohort"] == "v22"]),
                        "long": aggregate([r for r in rows if r["long_target"]]),
                        "compiled_explain": aggregate([r for r in rows if r["bucket"] == "compiled_explain"]),
                        "zero_model": aggregate([r for r in rows if not r["attempts"]])}
    old, new = reports["R0"]["long"], reports["R3"]["long"]
    reduction = 1 - new["known_input_tokens"] / old["known_input_tokens"] if (
        old["known_input_tokens"] and not (old["unknown_attempts"] or new["unknown_attempts"])
    ) else None
    shared = {case for case, r in left.items() if r["long_target"] and r["passed"] and right[case]["passed"]}
    common = {arm: aggregate([r for r in rows if r["case"] in shared]) for arm, rows in all_rows.items()}
    common_baseline = common["R0"]["known_input_tokens"]
    common_reduction = (
        1 - common["R3"]["known_input_tokens"] / common_baseline
        if common_baseline and not any(report["unknown_attempts"] for report in common.values()) else None
    )
    return {"arms": reports, "long_input_reduction": reduction,
            "long_common_pass": {"cases": sorted(shared), "input_reduction": common_reduction, "arms": common},
            "workflow_regressions": [case for case, r in left.items() if r["passed"] and not right[case]["passed"]],
            "workflow_improvements": [case for case, r in left.items() if not r["passed"] and right[case]["passed"]],
            "long_binding_failures": {arm: [r["case"] for r in rows if r["retained"] is False]
                                      for arm, rows in all_rows.items()},
            "historical_state_differences": [case for case, r in left.items() if r["cohort"] != "long"
                                             and any(r[k] != right[case][k] for k in (
                                                 "state_source", "state_actual", "state_operators", "activated",
                                             ))]}


def run(args):
    plan = read(args.registration)
    assert plan["stage"] == args.stage and plan["arms"] == ARMS
    preflight = snapshot("preflight")
    occupied = any(process["gpu_uuid"] == args.gpu_uuid for process in preflight["processes"])
    if occupied and not args.shared_gpu:
        raise RuntimeError("The registered 4090 is occupied. Resume the registered run when the card is free.")
    fingerprint = inputs(args)
    resume_number = len(list(args.output.glob("resume-services-*"))) + 1 if args.resume else None
    if args.resume:
        drivers = {"scripts/experiments/run_v9_memory.py", "scripts/experiments/v5_engine.py"}
        operational = {"source_sha256", "gpu_uuid", "shared_min_free_mib"}
        assert all(v == plan[k] for k, v in fingerprint.items() if k not in operational)
        assert {k: v for k, v in fingerprint["source_sha256"].items() if k not in drivers} == {
            k: v for k, v in plan["source_sha256"].items() if k not in drivers
        }
        write(args.output / f"resume-receipt-{resume_number:02d}.json", {
            "registration_sha256": file_sha(args.registration),
            "original_drivers": {driver: plan["source_sha256"][driver] for driver in sorted(drivers)},
            "resume_drivers": {driver: fingerprint["source_sha256"][driver] for driver in sorted(drivers)},
            "original_gpu_uuid": plan["gpu_uuid"], "resume_gpu_uuid": args.gpu_uuid,
            "shared_min_free_mib": fingerprint.get("shared_min_free_mib"), "gpu_preflight": preflight,
        })
    else:
        assert all(v == plan[k] for k, v in fingerprint.items())
    groups = {}
    for group in plan["blocks"][0].get("groups", {"current": []}):
        prefix = "v22-" if group == "v22" else ""
        groups[group] = (
            {c["id"]: c for c in read(args.data / f"{prefix}questions.json")},
            read(args.data / f"{prefix}gold.json"),
            {name: args.data / f"{prefix}{name}.sqlite" for name in INSTANCES},
        )
    service_output = args.output / f"resume-services-{resume_number:02d}" if args.resume else args.output
    service_output.mkdir(parents=True, exist_ok=False)
    engine_output = service_output / "engine"
    engine_output.mkdir()
    all_rows = {arm: [] for arm in ARMS}
    with monitor(service_output), resources(service_output, args.vllm_python, args.model_dir,
                                         args.embedding_dir) as resource, engine(
        engine_output, "suffix-global", args.model_dir, args.vllm_python, args.gpu_uuid,
        server_args=plan["engine_args"], extra_env={"PYTHONPATH": str(args.arctic_site)},
        shared_min_free_mib=fingerprint.get("shared_min_free_mib"),
    ) as endpoint:
        for index, block in enumerate(plan["blocks"], 1):
            for arm in block["arm_order"]:
                for group, case_ids in block.get("groups", {"current": block.get("conversations")}).items():
                    corpus, labels, databases = groups[group]
                    conversations = [corpus[case] for case in case_ids]
                    path = args.output / f"block-{index}-{arm}-{group}"
                    if args.resume and (path / "turns.jsonl").is_file():
                        rows = json_lines(path / "turns.jsonl")
                        wanted = {turn["id"] for conv in conversations for turn in conv["turns"]}
                        assert len(rows) == len(wanted) and {row["id"] for row in rows} == wanted
                        verdicts = read(path / "test-suite.json")
                        evidence = task_evidence(rows, verdicts, labels, path, group)
                        write(path / "task-evidence.json", evidence)
                        all_rows[arm].extend(evidence)
                        continue
                    path.mkdir()
                    config = order_settings(args, databases["primary"], path / "tasks.sqlite", endpoint, resource, ARMS[arm])
                    write(path / "app.json", config.model_dump(mode="json"))
                    with http_server("run_v9_memory:traced_app", path, "api", app_dir=Path(__file__).parent,
                                     env={"AGENTSERVE_CONFIG": str(path / "app.json"),
                                          "V9_MODEL_TRACE": str(path / "model-http.jsonl")}) as app:
                        rows, _ = asyncio.run(run_sessions(str(app.base_url), conversations, labels, config, path))
                    verdicts, _ = asyncio.run(audit_suite(rows, labels, databases, "state_on_demand", config.state_database, path))
                    evidence = task_evidence(rows, verdicts, labels, path, group)
                    write(path / "task-evidence.json", evidence)
                    all_rows[arm].extend(evidence)
    cases = {case for _, labels, _ in groups.values() for case in labels}
    assert all({r["case"] for r in rows} == cases and len(rows) == len(cases) for rows in all_rows.values())
    assert all(file_sha(path) == plan["data_sha256"][path.name]
               for _, _, databases in groups.values() for path in databases.values())
    receipt = {"stage": args.stage, "registration_sha256": file_sha(args.registration), **compare(all_rows)}
    write(args.output / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run"))
    parser.add_argument("--stage", choices=("pilot", "formal"), required=True)
    for field in ("historical", "data", "registration", "schema", "model-dir", "embedding-dir",
                  "arctic-site", "output"):
        parser.add_argument(f"--{field}", type=lambda raw: Path(raw).resolve(), required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--previous-v22", type=lambda raw: Path(raw).resolve())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shared-gpu", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    (freeze if args.command == "freeze" else run)(args)


if __name__ == "__main__":
    main()
