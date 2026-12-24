"""Frozen single-topic and interleaved-topic growth baseline on disposable state databases."""

import argparse
import asyncio
import hashlib
import itertools
import json
import random
import statistics
from pathlib import Path

from agentserve.domain.models import AgentError
from agentserve.memory.models import ContextPack
from agentserve.memory.state import StateChange, StateIntent, build_state, resolve_state
from agentserve.memory_timing import MemoryTiming, current
from agentserve.storage.memory import MemoryRepository
from agentserve.storage.repository import TaskRepository


LENGTHS = (12, 44, 100, 200, 500)
SEEDS = (9101, 9102, 9103)
SHAPES = ("revisions", "interleaved")
TOPICS = ("经营复盘", "经营复盘明细", "经营复盘华东", "经营复盘华南", "商品复盘", "客户复盘")
CITIES = ("Shanghai", "Shenzhen", "Beijing")
SESSION = "growth-session"
BASE_TIME = 1798000000


def encoded(value):
    return json.dumps(value, ensure_ascii=False)


def next_revision(turn, rng):
    choice = turn % 4
    if choice == 0:
        city = rng.choice(CITIES)
        return StateChange(field="city", operation="set", value=city, evidence=f"城市改为{city}")
    if choice == 1:
        month = rng.randrange(1, 12)
        return StateChange(field="date", operation="set", operator="range",
                           value=[f"2026-{month:02d}-01", f"2026-{month + 1:02d}-01"],
                           evidence=f"只看2026年{month}月")
    if choice == 2:
        amount = rng.randrange(100, 1000)
        return StateChange(field="amount", operation="set", operator="gte", value=amount,
                           evidence=f"成交金额至少{amount}元")
    return StateChange(field="amount", operation="delete", evidence="取消金额筛选")


async def build_prefix(path, shape, length, seed):
    repo = await TaskRepository.open(path)
    rng = random.Random(seed)
    topics = list(TOPICS if shape == "interleaved" else TOPICS[:1])
    rng.shuffle(topics)
    entries, tasks, memory, contexts = [], [], [], []
    originals = {}
    no_state = 0
    peak_entry_bytes = 0
    try:
        await repo.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        empty_bytes = path.stat().st_size
        for turn in range(1, length + 1):
            task_id = f"t{turn:04d}"
            name = topics[(turn - 1) % len(topics)]
            made_at = BASE_TIME + turn
            sparse = shape == "interleaved" and turn % 11 == 0
            status, question = "COMPLETED", "明确口径后继续查询"
            if sparse:
                status = "FAILED" if turn % 22 == 0 else "CANCELLED"
                no_state += 1
            else:
                change = next_revision(turn, rng)
                fresh = name not in originals
                restore = turn == length // 2 + 1 and not fresh
                intent = StateIntent(
                    name=name, action="new" if fresh else "resume" if restore else "refine",
                    version_id=f"turn:{originals[name][0]}" if restore else None,
                    changes=([StateChange(field="metric", operation="set", operator="describe",
                                          value="订单笔数", evidence="订单笔数"), change]
                             if fresh else [change]),
                )
                question = f'查看“{name}”订单笔数，{change.evidence}'
                state, target = build_state(intent, entries, name, question, turn, made_at, True)
                for binding in state["fields"].values():
                    if binding["source_task_id"] is None:
                        binding["source_task_id"] = task_id
                entry = {"entry_id": task_id, "task_id": task_id, "turn_no": turn, "state": state}
                entries.append(entry)
                originals.setdefault(name, (turn, task_id))
                entry_json = encoded(entry)
                memory.append((task_id, SESSION, task_id, turn, entry_json, "[]"))
                peak_entry_bytes = max(peak_entry_bytes, len(entry_json.encode()))
                pack = ContextPack(
                    encoded({"resolved_query_state": state, "current_question": question}),
                    [target["entry_id"]] if target else [], turn - 1, len(entries) - 1,
                    "growth-fixture", 0, {"state": state},
                )
                contexts.append((task_id, encoded(vars(pack))))
            tasks.append((task_id, SESSION, turn, encoded({"question": question}), status, made_at,
                          made_at + 60, "{}", encoded({"sql": None, "answer": None})))
        tasks.append(("probe", SESSION, length + 1, encoded({"question": "待评目标"}), "QUEUED",
                      BASE_TIME + length + 1, BASE_TIME + length + 61, "{}", None))

        async with repo.transaction() as conn:
            await conn.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?)",
                               (SESSION, "business_orders_v1", "growth-fixture", BASE_TIME,
                                len(entries), length + 2))
            await conn.executemany(
                """INSERT INTO tasks(task_id,session_id,turn_no,input_json,status,created_at,
                   deadline_at,config_json,report_json) VALUES (?,?,?,?,?,?,?,?,?)""", tasks,
            )
            await conn.executemany("INSERT INTO memory_entries VALUES(?,?,?,?,?,?)", memory)
            await conn.executemany("INSERT INTO memory_contexts VALUES(?,?)", contexts)
        await repo.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        plan = await repo.connection.execute_fetchall(
            "EXPLAIN QUERY PLAN SELECT * FROM memory_entries WHERE session_id=? AND turn_no<? "
            "ORDER BY turn_no,entry_id", (SESSION, length + 1),
        )
        latest = entries[-1]
        original_name = next((name for name in topics if name != latest["state"]["name"]), topics[0])
        original_turn, original_id = originals[original_name]
        unresolved = (
            StateIntent(action="resume", name="经营") if shape == "interleaved"
            else StateIntent(action="resume", name=original_name, version_id="turn:0")
        )
        probes = (
            ("independent", StateIntent(action="new"), None),
            ("recent", StateIntent(action="refine"), latest["entry_id"]),
            ("version", StateIntent(action="resume", name=original_name,
                                   version_id=f"turn:{original_turn}"), original_id),
            ("unresolved", unresolved, "MEMORY_CONTEXT_REQUIRED"),
        )
        fixture = {
            "entry_count": len(entries), "turns_without_state": no_state,
            "last_entry_json_bytes": len(memory[-1][4].encode()), "peak_entry_json_bytes": peak_entry_bytes,
            "last_snapshot_json_bytes": len(contexts[-1][1].encode()),
            "last_modification_questions": len(latest["state"]["modification_questions"]),
            "database_growth_bytes": path.stat().st_size - empty_bytes,
            "query_plan": [row["detail"] for row in plan],
        }
        return fixture, probes
    finally:
        await repo.close()


async def sample(path, probes):
    output = []
    for kind, intent, expected in probes:
        repo = await TaskRepository.open(path)
        try:
            for connection in ("reopened", "warm"):
                observation = MemoryTiming()
                token = current.set(observation)
                try:
                    data = await MemoryRepository(repo).inputs("probe", 2, purpose=kind)
                finally:
                    current.reset(token)
                entries = data["entries"]
                try:
                    _, _, target = resolve_state(intent, entries, entries[-1]["state"]["name"], None)
                    outcome = target["entry_id"] if target else None
                except AgentError as error:
                    outcome = error.code
                if outcome != expected:
                    raise AssertionError((path.name, kind, expected, outcome))
                output.append({"probe": kind, "connection": connection, "outcome": outcome,
                               **observation.storage[0]})
        finally:
            await repo.close()
    return output


async def run(output):
    output.mkdir(parents=True, exist_ok=False)
    design = list(itertools.product(SHAPES, LENGTHS, SEEDS))
    root = Path(__file__).resolve().parents[2]
    sources = (Path(__file__), root / "src/agentserve/storage/memory.py",
               root / "src/agentserve/storage/schema.py",
               root / "src/agentserve/memory/state.py", root / "src/agentserve/memory_timing.py")
    manifest = {"design": design, "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                    for p in sources}}
    (output / "manifest.json").write_text(encoded(manifest) + "\n", encoding="utf-8")
    scenarios = []
    for shape, length, seed in design:
        path = output / f"{shape}-{length}-{seed}.sqlite"
        fixture, probes = await build_prefix(path, shape, length, seed)
        observations = await sample(path, probes)
        assert all(row["entry_rows"] == fixture["entry_count"] for row in observations)
        scenarios.append({"shape": shape, "length": length, "seed": seed, **fixture,
                          "observations": observations})
    (output / "growth.json").write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")
    groups = []
    for shape, length in itertools.product(SHAPES, LENGTHS):
        rows = [s for s in scenarios if s["shape"] == shape and s["length"] == length]
        reads = {mode: statistics.median(
            sample["phases"]["total"]["seconds"] * 1000
            for s in rows for sample in s["observations"] if sample["connection"] == mode
        ) for mode in ("reopened", "warm")}
        groups.append({
            "shape": shape, "length": length,
            "entry_range": [min(s["entry_count"] for s in rows), max(s["entry_count"] for s in rows)],
            "median_json_bytes": statistics.median(s["observations"][0]["returned_json_bytes"] for s in rows),
            "median_last_entry_json_bytes": statistics.median(s["last_entry_json_bytes"] for s in rows),
            "median_last_snapshot_json_bytes": statistics.median(s["last_snapshot_json_bytes"] for s in rows),
            "median_database_growth_bytes": statistics.median(s["database_growth_bytes"] for s in rows),
            "median_read_ms": reads,
        })
    receipt = {"scenarios": len(scenarios), "probes": sum(len(s["observations"]) for s in scenarios),
               "groups": groups}
    (output / "growth-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(encoded(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args().output))
