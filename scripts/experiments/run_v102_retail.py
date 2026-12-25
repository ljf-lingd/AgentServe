"""Run V10.2 workbench pairs with independent closed-loop decisions and receipts."""

import argparse
import asyncio
import random
import signal
import time
from collections import defaultdict
from pathlib import Path

import httpx

from gpu_monitor import monitor
from retail_replay import DATABASE
from run_v101_retail import fingerprint
from run_v10_retail import APP_ORIGIN, CONCURRENCY, WEB_MODE, PairedMetadataTrace
from run_v5_phase import interrupt
from v5_engine import engine, resources
from v5_phase_evidence import audit
from v6_phase_benchmark import MODEL, ROOT, distribution
from v102_retail_cases import load_split, read, sha, write
from v102_retail_score import evaluate, summarize
from v102_resource import token_totals

from agentserve.api.app import create_app
from agentserve.config import Settings
from agentserve.storage.memory import MemoryRepository


ARMS = ("baseline", "candidate")
CONFIG = ROOT / "configs/app.v101.json"


async def execute(settings, goals, warmup, output, *, transport=None, resource_transport=None):
    transport = transport or PairedMetadataTrace()
    app = create_app(settings, web_mode=WEB_MODE, model_transport=transport,
                     resource_transport=resource_transport)
    observations = {}
    sessions = {}
    timings = {}
    try:
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url=APP_ORIGIN,
            headers={"Origin": APP_ORIGIN}, timeout=90,
        ) as client:
            application = app.state.tasks
            repository = MemoryRepository(application.repository)

            async def conversation(goal):
                created = await client.post("/sessions", json={"database_id": DATABASE})
                session_id = created.raise_for_status().json()["session_id"]
                source_id = None

                async def submit(question):
                    nonlocal source_id
                    accepted = await client.post("/tasks", json={
                        "database_id": DATABASE, "mode": "sql", "session_id": session_id,
                        "question": question,
                    })
                    task_id = accepted.raise_for_status().json()["task_id"]
                    async with asyncio.timeout(settings.task_timeout_seconds + 20):
                        while True:
                            visible = (await client.get(f"/tasks/{task_id}")).raise_for_status().json()
                            if visible["status"] not in {"QUEUED", "RUNNING"}:
                                break
                            await asyncio.sleep(.05)
                    task = await application.get(task_id)
                    board = await repository.history(session_id, full=True)
                    active = next((row["task_id"] for row in reversed(board)
                                   if row["status"] == "COMPLETED" and (row["report"] or {}).get("sql")
                                   and ((row["report"] or {}).get("query_result") or {}).get("status") == "ok"
                                   and not row["report"]["query_result"]["truncated"]), None)
                    row = {"task": task, "visible": visible, "goal": goal["id"],
                           "journal": await application.dispatcher.steps.history(task_id),
                           "events": await application.repository.events(task_id),
                           "source_before": source_id, "source_after": active}
                    source_id = active
                    observations[task_id] = row
                    return row

                result = await evaluate(goal, submit)
                sessions[goal["id"]] = result

            await conversation(warmup)
            warm = sessions.pop(warmup["id"])
            if not warm["session_pass"]:
                raise RuntimeError(f"Common warmup failed: {warm['first']}")
            write(output / "warmup.json", {"session": warm, "calls": transport.calls})
            observations.clear()
            transport.calls.clear()
            timings["start_monotonic"] = time.monotonic()
            timings["start_utc"] = time.time()
            for start in range(0, len(goals), CONCURRENCY):
                async with asyncio.TaskGroup() as batch:
                    for goal in goals[start:start + CONCURRENCY]:
                        batch.create_task(conversation(goal))
            timings["terminal_monotonic"] = time.monotonic()
            timings["terminal_utc"] = time.time()
    finally:
        write(output / "tasks.json", observations)
        write(output / "sessions.json", sessions)
        write(output / "model-http.json", transport.calls)
        write(output / "window.json", timings)
    trace = audit(observations, transport.calls, "suffix-global")
    write(output / "trace.json", trace)
    return sessions, ledger(sessions, transport.calls, trace, timings)


def ledger(sessions, calls, trace, timings):
    metrics = summarize(sessions)
    counts = defaultdict(list)
    for goal in sessions.values():
        for row in goal["turns"]:
            task = row["task"]
            attempts = row["journal"]["attempts"]
            phases = {step["step_no"]: step["input"].get("purpose") or
                      ("sql" if step["input"].get("query") else "answer")
                      for step in row["journal"]["steps"] if step["kind"] == "model"}
            for attempt in attempts:
                request_id = attempt["request_id"]
                if request_id and attempt["step_no"] in phases:
                    counts[request_id].append((goal["id"], task["task_id"], attempt["step_no"],
                                               attempt["attempt_id"], phases[attempt["step_no"]]))
    links = []
    for call in calls:
        request_id = call.get("request_id")
        matches = counts.get(request_id, [])
        links.append({"request_id": request_id, "link": matches[0] if len(matches) == 1 else None,
                      "usage": call.get("usage"), "http_seconds": call["http_seconds"]})
    denominators = {"request": len(calls), "workflow": metrics["workflow_pass"],
                    "goal": metrics["goal_pass"], "session": metrics["session_pass"]}
    metrics.update(token_totals((link["usage"] for link in links), denominators))
    metrics.update(
        linked_requests=sum(link["link"] is not None for link in links),
        committed_model_steps=trace["committed_model_steps"], linked_steps=trace["linked_steps"],
        window_seconds=timings["terminal_monotonic"] - timings["start_monotonic"],
        jct=distribution(row["task"]["ended_at"] - row["task"]["created_at"]
                         for s in sessions.values() for row in s["turns"]),
        goal_seconds=distribution(s["turns"][-1]["task"]["ended_at"] -
                                  s["turns"][-(2 if s["stopped"].startswith("followup") else 1)]
                                  ["task"]["created_at"] for s in sessions.values()),
    )
    return metrics | {"request_links": links}


def compare(runs):
    a, b = (runs[arm] for arm in ARMS)
    if a.keys() != b.keys():
        raise ValueError("Mismatched paired goals")
    cells = defaultdict(lambda: defaultdict(int))
    clusters = defaultdict(list)
    paired = {key: 0 for key in ("both_pass", "baseline_only", "candidate_only", "both_fail")}
    fixed, regressed, extra_wrong_asks, extra_wrong_sql = [], [], [], []
    for key, old in a.items():
        new = b[key]
        cell = cells[old["family"]]
        cell["goals"] += 1
        for arm, observed in zip(ARMS, (old, new), strict=True):
            cell[f"{arm}_session_pass"] += observed["session_pass"]
            cell[f"{arm}_goal_pass"] += observed["goal_pass"]
        left_pass, right_pass = old["session_pass"], new["session_pass"]
        pair_key = (("both_fail", "candidate_only"), ("baseline_only", "both_pass"))[left_pass][right_pass]
        paired[pair_key] += 1
        clusters[old["cluster"]].append(int(right_pass) - int(left_pass))
        if new["session_pass"] and not old["session_pass"]:
            fixed.append(key)
        if old["session_pass"] and not new["session_pass"]:
            regressed.append(key)
        if old["expected"] != "clarify" and new["first"]["actual"] == "clarification" and old["first"]["actual"] != "clarification":
            extra_wrong_asks.append(key)
        for left, right in zip(old["turns"], new["turns"]):
            if right["expected"] != "query" and "premature_query" in right["score"]["failures"] and (
                "premature_query" not in left["score"]["failures"]
            ):
                extra_wrong_sql.append(key)
                break
    counts = summarize(b)
    must_ask = counts["must_ask"]
    gate = (bool(fixed) and not (regressed or extra_wrong_asks or extra_wrong_sql) and must_ask > 0
            and counts["correct_ask"] / must_ask >= .90 and counts["recovered"] / must_ask >= .85)
    return {"structure": cells, "metrics": {arm: summarize(rows) for arm, rows in runs.items()},
            "paired_sessions": paired, "cluster_summary": clustered_gain(clusters),
            "fixed": fixed, "regressed": regressed, "new_wrong_asks": extra_wrong_asks,
            "new_premature_sql": extra_wrong_sql, "automatic_quality_gate": gate}


def clustered_gain(clusters, *, seed=102, draws=4000):
    groups = [(sum(values), len(values)) for _, values in sorted(clusters.items())]
    if len(groups) < 2:
        return {"clusters": len(groups), "bootstrap_95": None}
    randomizer = random.Random(seed)
    gains = []
    for _ in range(draws):
        replicate = randomizer.choices(groups, k=len(groups))
        gains.append(sum(gain for gain, _ in replicate) / sum(n for _, n in replicate))
    gains.sort()
    total_gain, total_n = map(sum, zip(*groups, strict=True))
    removed = [(total_gain - gain) / (total_n - n) for gain, n in groups]
    return {"clusters": len(groups), "seed": seed, "draws": draws,
            "bootstrap_95": [gains[int(.025 * draws)], gains[int(.975 * draws) - 1]],
            "leave_one_cluster_out": [min(removed), max(removed)]}


def measure(args, identity, directory, goals, warmup, arm):
    config = read(CONFIG)
    retail = config["databases"][DATABASE]
    retail.update(path=str(args.database), schema_path=str(args.schema))
    config.update(databases={DATABASE: retail}, state_database=str(directory / "tasks.sqlite"),
                  serving_profile=None, model=MODEL, knowledge=None, metric=None, analysis_enabled=False,
                  task_concurrency=CONCURRENCY, llm_concurrency=CONCURRENCY, retail_followup=True,
                  retail_clarification=(arm == "candidate"))
    directory.mkdir()
    with monitor(directory), resources(
        directory, args.vllm_python, args.model_dir, args.embedding_dir
    ) as resource, engine(
        directory, "suffix-global", args.model_dir, args.vllm_python, args.gpu_uuid,
        server_args=identity["engine_args"], extra_env={"PYTHONPATH": str(args.arctic_site)},
        shared_min_free_mib=identity.get("shared_min_free_mib"),
    ) as endpoint:
        config["base_url"], config["memory"]["resources_url"] = endpoint, resource
        write(directory / "app.json", config)
        sessions, receipt = asyncio.run(execute(Settings.model_validate(config), goals, warmup, directory))
        write(directory / "receipt.json", receipt)
    return sessions, {k: v for k, v in receipt.items() if k != "request_links"}


def run(args):
    manifest_path = args.frozen / "manifest.json"
    manifest = read(manifest_path)
    goals = load_split(args.frozen, args.phase)
    warmup, = load_split(args.frozen, "warmup")
    if sha(args.database) != manifest["database_sha256"] or sha(args.schema) != manifest["schema_sha256"]:
        raise ValueError("Database or schema differs from the frozen independent references")
    # The V10.1 identity helper expects the older manifest name. Use its engine and model
    # identity with an explicit V10.2 workload and source manifest.
    identity = fingerprint(args, manifest | {
        "warmup_sha256": manifest["partitions"]["warmup"]["sha256"],
    }, args.frozen / f"{args.phase}.json", manifest_name="manifest.json")
    identity["programs_sha256"].update({
        path.relative_to(ROOT).as_posix(): sha(path)
        for path in (Path(__file__), Path(__file__).with_name("v102_resource.py"),
                     *Path(__file__).parent.glob("v102_retail_*.py"))
    })
    if args.shared_gpu:
        identity["shared_min_free_mib"] = 32_000
    by_id = {g["id"]: g for g in goals}
    if args.phase == "holdout":
        development = read(args.development / "comparison.json")
        prior = read(args.development / "registration.json")
        if not development["automatic_quality_gate"] or prior["identity"]["programs_sha256"] != identity["programs_sha256"]:
            raise ValueError("Formal trial requires the same candidate to pass development")
        groups = [[by_id[key] for key in block] for block in manifest["holdout_blocks"]]
        orders = [ARMS, ARMS[::-1]]
    else:
        groups, orders = [goals], [ARMS]
    args.output.mkdir()
    write(args.output / "registration.json", {
        "run_id": args.output.parent.name, "phase": args.phase, "identity": identity,
        "evidence": "server_gpu_qwen", "arms": dict(zip(ARMS, (False, True), strict=True)),
        "timing_evidence": "shared GPU observation" if args.shared_gpu else "quality workload timing",
        "review_ids": manifest["review_ids"] if args.phase == "holdout" else [],
        "blocks": [{"goal_ids": [g["id"] for g in group], "order": order}
                   for group, order in zip(groups, orders, strict=True)],
        "concurrency": CONCURRENCY, "warmup_per_arm_block": 1, "max_user_turns": 4,
        "gates": {"correct_ask": .90, "recovery": .85, "regressions": 0, "net_session_gain": 1},
    })
    runs = {arm: {} for arm in ARMS}
    receipts = {arm: [] for arm in ARMS}
    for i, (group, order) in enumerate(zip(groups, orders, strict=True), 1):
        for arm in order:
            print(f"block={i} arm={arm} goals={len(group)}", flush=True)
            sessions, receipt = measure(args, identity, args.output / f"block-{i}-{arm}", group, warmup, arm)
            if sessions.keys() != {g["id"] for g in group} or sessions.keys() & runs[arm].keys():
                raise ValueError("Missing or duplicate trial goals")
            if sha(args.database) != identity["database_sha256"]:
                raise ValueError("The read-only database changed")
            runs[arm].update(sessions)
            receipts[arm].append(receipt)
    result = compare(runs)
    result["blocks"] = receipts
    result["automatic_quality_gate"] &= all(
        r["requests"] > 0 and r["linked_steps"] == r["committed_model_steps"]
        for blocks in receipts.values() for r in blocks
    )
    write(args.output / "comparison.json", result)
    print(result["metrics"], result["automatic_quality_gate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "holdout"))
    parser.add_argument("output", type=Path)
    for name in ("frozen", "database", "schema", "model-dir", "embedding-dir", "arctic-site"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--shared-gpu", action="store_true", help="Allow co-residency with V9 headroom")
    parser.add_argument("--development", type=Path)
    args = parser.parse_args()
    if args.phase == "holdout" and not args.development:
        parser.error("--development is required for a formal trial")
    signal.signal(signal.SIGTERM, interrupt)
    run(args)
