"""Full frozen V9.1 matrix through the actual runtime and staged memory options."""

import argparse
import asyncio
import hashlib
import json
import shutil
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import httpx
from tokenizers import Tokenizer

from agentserve.agents.order_sql import compile_order_sql
from agentserve.analysis.report import read
from agentserve.config import MemorySettings
from agentserve.domain.models import AgentError, RunReport, TaskInput
from agentserve.memory.resources import MemoryResources
from agentserve.memory.runtime import MemoryRuntime
from agentserve.memory_timing import MemoryTiming, current, phase
from agentserve.storage.repository import TaskRepository


OPTIONS = ("legacy", "bounded_reads", "lazy_planner", "projected_history")


async def silent(kind, payload):
    pass


async def probes(path, resources):
    repo = await TaskRepository.open(path)
    try:
        rows = await repo.connection.execute_fetchall(
            "SELECT entry_json FROM memory_entries ORDER BY turn_no,entry_id LIMIT 1",
        )
        name = json.loads(rows[0]["entry_json"])["state"]["name"]
        trial = {
            "independent": "这是另一个独立问题，独立统计Shanghai订单笔数，只输出笔数。",
            "recent": "继续，保留所有条件和输出，重新查询。",
            "version": f'恢复“{name}”的 turn:1，保持原有筛选和输出，重新查询。',
            "unresolved": '恢复“从未定义的分析”原版，重新查询。',
        }
        evidence = []
        for bucket, question in trial.items():
            task = TaskInput(database_id="business_orders_v1", session_id="growth-session", question=question)
            for option in OPTIONS:
                journal = SimpleNamespace(store=SimpleNamespace(tasks=repo), version=0)
                model = SimpleNamespace(settings=SimpleNamespace(
                    sql_prompt_version="evidence_v22", retail_followup=False,
                ))
                runtime = MemoryRuntime(model, resources,
                                        MemorySettings(policy="state_on_demand", optimization=option))
                async with repo.transaction() as conn:
                    await conn.execute("DELETE FROM memory_contexts WHERE task_id='probe'")
                    await conn.execute("UPDATE tasks SET status='RUNNING' WHERE task_id='probe'")
                timing = MemoryTiming()
                token = current.set(timing)
                pack, error = None, None
                started = time.monotonic()
                try:
                    with phase("runtime_prepare"):
                        pack = await runtime.prepare(task, RunReport("probe", task.model_dump()), silent,
                                                     journal, started + 15)
                except AgentError as exc:
                    error = exc.code
                finally:
                    current.reset(token)
                value = asdict(pack) if pack else None
                snapshot = hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                evidence.append({
                    "bucket": bucket, "option": option, "error": error,
                    "snapshot_sha256": snapshot,
                    "compiled_sql": compile_order_sql(pack.plan["state"]) if pack else None,
                    "timing": timing.payload(),
                })
        for bucket in trial:
            group = [row for row in evidence if row["bucket"] == bucket]
            assert len({(r["snapshot_sha256"], r["error"], r["compiled_sql"]) for r in group}) == 1, (
                path.name, bucket, group,
            )
        return evidence
    finally:
        await repo.close()


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = read(args.growth / "manifest.json")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def count(request):
        payload = json.loads(request.content)
        return httpx.Response(200, json={"counts": [len(tokenizer.encode(t, add_special_tokens=False).ids)
                                                     for t in payload["texts"]]})

    records = []
    async with httpx.AsyncClient(base_url="http://tokenizer", transport=httpx.MockTransport(count)) as client:
        for shape, length, seed in manifest["design"]:
            file = f"{shape}-{length}-{seed}.sqlite"
            path = args.output / file
            shutil.copyfile(args.growth / file, path)
            records.extend({"shape": shape, "length": length, "seed": seed, **row}
                           for row in await probes(path, MemoryResources(client)))
    groups = defaultdict(list)
    for row in records:
        groups[row["shape"], row["length"], row["bucket"], row["option"]].append(row)
    summary = []
    for (shape, length, bucket, option), rows in groups.items():
        phases = [row["timing"]["phases"] for row in rows]
        reads = [[s for s in row["timing"]["storage"] if s["kind"] == "inputs"] for row in rows]
        summary.append({
            "shape": shape, "length": length, "bucket": bucket, "option": option,
            "returned_bytes": median(sum(s.get("returned_json_bytes", 0) for s in ops) for ops in reads),
            "entry_rows": median(sum(s.get("entry_rows", 0) for s in ops) for ops in reads),
            "read_ms": median(sum(s["phases"]["total"]["seconds"] for s in ops) * 1000 for ops in reads),
            "planner_assembly_ms": median(p.get("planner_assembly", {}).get("seconds", 0) * 1000 for p in phases),
            "errors": [row["error"] for row in rows if row["error"]],
        })
    receipt = {"scenarios": len(manifest["design"]), "equivalent_probes": len(records) // len(OPTIONS),
               "preparations": len(records), "summary": summary}
    for name, data in (("records", records), ("receipt", receipt)):
        (args.output / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "summary"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--growth", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
