"""Freeze V10 retail workloads, replay archived C4 errors, and run the live baseline."""

import argparse
import asyncio
import json
import re
import sqlite3
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import httpx
from gpu_monitor import monitor
from retail_history import freeze_ephemeral_fields, write_json
from retail_replay import DATABASE, case, gold, match
from run_v5_phase import interrupt
from run_v5_suffix import arguments
from v5_engine import engine, environment, resources, verify_model
from v5_phase_evidence import ModelTrace, audit
from v6_phase_benchmark import ENGINE_ENV, MODEL, ROOT, distribution, file_sha
from v10_retail_cases import FAMILIES, SALES, workload

from agentserve.agents.retail_sql import bind_retail_month_country
from agentserve.api.app import create_app
from agentserve.application.service import COVERAGE_NOTICE
from agentserve.config import Settings


CONCURRENCY = 4
CONFIG = ROOT / "configs/app.v8.json"
WEB_MODE = "demo"
APP_ORIGIN = "http://127.0.0.1"


def read(path):
    return json.loads(path.read_bytes())


def freeze(args):
    before = file_sha(args.database)
    work = {split: workload(split) for split in ("development", "holdout")}
    questions = {split: {turn["question"] for session in sessions for turn in session["turns"]}
                 for split, sessions in work.items()}
    if questions["development"] & questions["holdout"]:
        raise ValueError(f"Development and holdout have shared questions: {questions['development'] & questions['holdout']}")
    for split, sessions in work.items():
        for session in sessions:
            for number, turn in enumerate(session["turns"], 1):
                turn["id"] = f"{session['id']}-{number}"
                if turn["kind"] == "query":
                    turn.update(gold(args.database, [[turn]])[0][0])
        write_json(args.output / f"{split}.json", sessions)
    warmup = gold(args.database, [[case("日本", "2011-05", SALES)]])[0][0]
    write_json(args.output / "warmup.json", {**warmup, "id": "warmup", "kind": "query",
                                              "source": None, "operations": {}})
    if file_sha(args.database) != before:
        raise ValueError("Read-only reference pass changed the retail database")
    write_json(args.output / "workloads.json", {
        "database_sha256": before, "schema_sha256": file_sha(args.schema),
        "splits": {split: {"sessions": len(sessions), "turns": sum(len(s["turns"]) for s in sessions),
                           "sha256": file_sha(args.output / f"{split}.json")}
                   for split, sessions in work.items()},
        "warmup_sha256": file_sha(args.output / "warmup.json"),
    })


def replay_archive(args):
    rows = []
    reference = gold(args.database, [[case("荷兰", "2011-11", SALES)]])[0][0]["expected"]
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for path in sorted(args.archive.glob("matrix-*/attempt-*/retail.json")):
            for session in read(path)["sessions"]:
                for prior, target in zip(session["turns"], session["turns"][1:]):
                    if target["question"] != "再看2011 年 11 月呢？" or target["correct"]:
                        continue
                    original = target["sql"]
                    bound = bind_retail_month_country(target["question"], prior["sql"], original)
                    observed = connection.execute(original).fetchall()
                    repaired = connection.execute(bound).fetchall()
                    rows.append({"archive": str(path), "task_id": target["task_id"], "original": original,
                                 "source": prior["sql"], "baseline": bound, "observed": observed,
                                 "baseline_rows": repaired, "correct": repaired == reference})
    if len(rows) != 8 or not all(row["correct"] and row["observed"] != reference for row in rows):
        raise ValueError("Expected all eight archived observations to reproduce the old error and baseline fix")
    write_json(args.output / "historical-replay.json", {"unique_cases": 1, "observations": rows,
                                                         "reference": reference})


def memory_input(steps):
    for step in steps:
        if step["kind"] == "model" and step["input"].get("query"):
            for message in step["input"]["messages"]:
                content = message.get("content") or ""
                start = content.find('\n{"recent_turns":')
                if start >= 0:
                    value, offset = json.JSONDecoder().raw_decode(content, start + 1)
                    selected = content[offset:].partition("\nLatest successful query: ")[2]
                    return value["recent_turns"], selected.split("\n", 1)[0] or None
    return [], None


def verdict(target, task, steps, prior):
    report = task.get("report") or {}
    reply_sql = [(step["output"] or {}).get("reply", {}).get("sql") for step in steps
                 if step["kind"] == "model" and step["input"].get("query")]
    recent, selected = memory_input(steps)
    source = target["source"]
    source_sql = (prior[source - 1]["task"].get("report") or {}).get("sql") if source else None
    selected_turn = next((row["turn_no"] for row in reversed(recent)
                          if row["status"] == "COMPLETED" and row["sql"] and row["sql"] == selected), None)
    recovered = ((report.get("memory_context") or {}).get("plan") or {}).get("retail_recovery")
    metric_changed = ((report.get("memory_context") or {}).get("plan") or {}).get("retail_metric_change")
    binding = recovered or metric_changed
    answer = report.get("answer") or ""
    actual = ("query" if report.get("sql") else "coverage" if answer.startswith(COVERAGE_NOTICE) else
              "clarify" if re.search(r"[？?]\s*$", answer) else "other")
    correct = task["status"] == "COMPLETED" and actual == target["kind"]
    if correct and actual == "query":
        correct = match(report.get("query_result"), target)
    return {"correct": correct, "actual": actual, "expected_source": source, "source_sql": source_sql,
            "source_visible": any(row["turn_no"] == source and row["status"] == "COMPLETED" and row["sql"]
                                  for row in recent) if source else None,
            "recent_turns": [row["turn_no"] for row in recent],
            "selected_turn": binding["source_turn"] if binding else selected_turn,
            "recovered": recovered, "metric_changed": metric_changed,
            "selected_sql": selected, "candidate_sql": reply_sql, "executed_sql": report.get("sql")}


class PairedMetadataTrace(ModelTrace):
    async def handle_async_request(self, request):
        payload = json.loads(request.content)
        freeze_ephemeral_fields(payload["messages"], 4)
        headers = request.headers.copy()
        headers.pop("Content-Length", None)
        normalized = httpx.Request(request.method, request.url, json=payload, headers=headers,
                                   extensions=request.extensions)
        return await super().handle_async_request(normalized)


async def execute(settings, sessions, warmup, output, *, normalize_metadata=False, workload_window=None):
    transport = PairedMetadataTrace() if normalize_metadata else ModelTrace()
    app = create_app(settings, web_mode=WEB_MODE, model_transport=transport)
    rows = {}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url=APP_ORIGIN, headers={"Origin": APP_ORIGIN}, timeout=90,
    ) as client:
        application = app.state.tasks

        async def conversation(session):
            created = await client.post("/sessions", json={"database_id": DATABASE})
            session_id = created.raise_for_status().json()["session_id"]
            prior = []
            for target in session["turns"]:
                accepted = await client.post("/tasks", json={"database_id": DATABASE, "mode": "sql",
                                             "session_id": session_id, "question": target["question"]})
                task_id = accepted.raise_for_status().json()["task_id"]
                path = f"/tasks/{task_id}"
                async with asyncio.timeout(settings.task_timeout_seconds + 20):
                    while True:
                        visible = (await client.get(path)).raise_for_status().json()
                        if visible["status"] not in {"QUEUED", "RUNNING"}:
                            break
                        await asyncio.sleep(.08)
                task = await application.get(task_id)
                steps = await application.dispatcher.steps.history(task_id)
                events = await application.repository.events(task_id)
                row = {"session": session["id"], "family": session["family"], "target": target,
                       "task": task, "visible": visible, "journal": steps, "events": events,
                       **verdict(target, task, steps["steps"], prior)}
                prior.append(row)
                rows[target["id"]] = row
            print(json.dumps({"session": session["id"], "correct": sum(r["correct"] for r in prior),
                              "turns": len(prior)}), flush=True)

        try:
            await conversation({"id": "warmup", "family": "warmup", "turns": [warmup]})
            if not rows.pop("warmup")["correct"]:
                raise RuntimeError("The common warmup did not match independent gold")
            transport.calls.clear()
            async with workload_window if workload_window is not None else nullcontext():
                for start in range(0, len(sessions), CONCURRENCY):
                    await asyncio.gather(*(conversation(s) for s in sessions[start:start + CONCURRENCY]))
        finally:
            write_json(output / "tasks.json", rows)
            write_json(output / "model-http.json", transport.calls)
    return rows, audit(rows, transport.calls, "suffix-global")


def summarize(rows, trace):
    families = {}
    for family in FAMILIES:
        selected = [row for row in rows.values() if row["family"] == family]
        sessions = {row["session"] for row in selected}
        failed = {row["session"] for row in selected if not row["correct"]}
        families[family] = {"correct": sum(row["correct"] for row in selected), "turns": len(selected),
                            "complete_sessions": len(sessions - failed), "sessions": len(sessions)}
    usage = [item["call"].get("usage") for steps in trace["cases"].values() for item in steps if item["call"]]
    required = [row for row in rows.values() if row["expected_source"] is not None]
    misses = [{k: row[k] for k in ("target", "actual", "source_visible", "selected_turn", "candidate_sql", "executed_sql")}
              | {"answer": (row["task"].get("report") or {}).get("answer"), "error": row["task"].get("error")}
              for row in rows.values() if not row["correct"]]
    return {"families": families, "turns": len(rows), "correct": sum(row["correct"] for row in rows.values()),
            "complete_sessions": sum(row["complete_sessions"] for row in families.values()),
            "statuses": dict(Counter(row["task"]["status"] for row in rows.values())),
            "source_required": len(required), "source_visible": sum(bool(row["source_visible"]) for row in required),
            "source_selected": sum(row["selected_turn"] == row["expected_source"] for row in required),
            "model": {k: v for k, v in trace.items() if k != "cases"},
            "usage_known": sum(bool(u) for u in usage), "prompt_tokens": sum(u["prompt_tokens"] for u in usage if u),
            "completion_tokens": sum(u["completion_tokens"] for u in usage if u),
            "jct": distribution(row["task"]["ended_at"] - row["task"]["created_at"] for row in rows.values()),
            "failures": misses}


def run(args):
    frozen = read(args.output / "workloads.json")
    development = args.output / "development.json"
    warmup = args.output / "warmup.json"
    if (file_sha(development), file_sha(warmup), file_sha(args.database), file_sha(args.schema)) != (
        frozen["splits"]["development"]["sha256"], frozen["warmup_sha256"],
        frozen["database_sha256"], frozen["schema_sha256"],
    ):
        raise ValueError("Baseline inputs differ from the server freeze")
    output = args.output / "development-workbench-baseline"
    output.mkdir()
    extension, = args.arctic_site.glob("arctic_inference/suffix_decoding/_C.cpython-311-*.so")
    plan = {"run_id": args.output.name, "baseline": "V8 bindings and V9 projected_history", "web_mode": WEB_MODE,
            "configuration_sha256": file_sha(CONFIG), "workloads_sha256": file_sha(args.output / "workloads.json"),
            "source_sha256": {p.relative_to(ROOT).as_posix(): file_sha(p) for p in (
                *sorted((ROOT / "src/agentserve").rglob("*.py")),
                *(Path(__file__).with_name(name) for name in (
                    "run_v10_retail.py", "v10_retail_cases.py", "v5_engine.py", "v5_phase_evidence.py",
                    "retail_replay.py", "run_v5_suffix.py", "gpu_monitor.py", "memory_resources.py")),
            )}, "gpu_uuid": args.gpu_uuid, "engine_args": arguments("suffix-global"), "engine_env": ENGINE_ENV,
            "arctic_extension_sha256": file_sha(extension), "environment": environment(args.vllm_python),
            "model_snapshot": verify_model(args.model_dir), "concurrency": CONCURRENCY, "warmup_turns": 1}
    write_json(output / "registration.json", plan)
    config = read(CONFIG)
    retail = config["databases"][DATABASE]
    retail.update(path=str(args.database), schema_path=str(args.schema))
    config.update(databases={DATABASE: retail}, state_database=str(output / "tasks.sqlite"),
                  serving_profile=None, model=MODEL, knowledge=None, metric=None, analysis_enabled=False,
                  task_concurrency=CONCURRENCY, llm_concurrency=CONCURRENCY)
    config["memory"]["optimization"] = "projected_history"
    with monitor(output), resources(output, args.vllm_python, args.model_dir, args.embedding_dir) as resource, engine(
        output, "suffix-global", args.model_dir, args.vllm_python, args.gpu_uuid,
        server_args=plan["engine_args"], extra_env={"PYTHONPATH": str(args.arctic_site)},
    ) as endpoint:
        config["base_url"], config["memory"]["resources_url"] = endpoint, resource
        settings = Settings.model_validate(config)
        write_json(output / "app.json", config)
        rows, trace = asyncio.run(execute(settings, read(development), read(warmup), output))
    if file_sha(args.database) != frozen["database_sha256"]:
        raise ValueError("The query database changed during the baseline")
    write_json(output / "trace.json", trace)
    write_json(output / "receipt.json", summarize(rows, trace))


def main():
    import signal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Optional C4 archive for the historical SQL replay")
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--arctic-site", type=Path, required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupt)
    if not (args.output / "workloads.json").exists():
        freeze(args)
    if args.archive and not (args.output / "historical-replay.json").exists():
        replay_archive(args)
    if not args.freeze_only:
        run(args)


if __name__ == "__main__":
    main()
