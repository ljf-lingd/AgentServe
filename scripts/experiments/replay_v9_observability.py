"""Pair the V9.0 preparation path with the same frozen histories and tokenizer."""

import argparse
import asyncio
import hashlib
import json
import sqlite3
import time
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
from tokenizers import Tokenizer

from agentserve.analysis.report import read
from agentserve.config import MemorySettings
from agentserve.domain.models import AgentError, RunReport, TaskInput
from agentserve.memory.resources import MemoryResources
from agentserve.memory.runtime import MemoryRuntime
from agentserve.storage.repository import TaskRepository


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def snapshot_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def frozen_turns(archive, frozen):
    expected = {
        turn["id"]: (conversation["id"], turn["question"])
        for conversation in read(frozen / "questions.json")
        for turn in conversation["turns"]
    }
    rows = [json.loads(line) for line in (archive / "turns.jsonl").read_text("utf-8").splitlines()]
    observed = {row["id"]: (row["conversation"], row["question"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("The archive differs from the frozen replay denominator")
    return sorted(rows, key=lambda row: (row["conversation"], row["task"]["turn_no"]))


async def replay_repository(path, rows, runtime, *, observed, recovery, previous):
    if observed:
        from agentserve.memory_timing import MemoryTiming, current, phase
    repo = await TaskRepository.open(path)
    revisions = {}
    try:
        for row in rows:
            archived = row["task"]
            task_id = archived["task_id"]
            task = TaskInput(
                database_id=row["database_id"], question=row["question"],
                session_id=archived["session_id"],
            )
            report = RunReport(task_id, task.model_dump(exclude_none=True))
            observation = MemoryTiming() if observed else None
            journal = SimpleNamespace(store=SimpleNamespace(tasks=repo), version=archived["version"])
            if recovery:
                if previous[row["id"]]["context_sha256"] is None:
                    continue
            else:
                revision = revisions.get(task.session_id, 0)
                revisions[task.session_id] = revision + (archived["status"] == "COMPLETED")
                async with repo.transaction() as conn:
                    await conn.execute("DELETE FROM memory_contexts WHERE task_id=?", (task_id,))
                    await conn.execute("UPDATE tasks SET status='RUNNING' WHERE task_id=?", (task_id,))
                    await conn.execute(
                        "UPDATE sessions SET revision=? WHERE session_id=?", (revision, task.session_id),
                    )

            async def emit(kind, payload):
                pass  # Persistence and cancellation are exercised by the Task API regression.

            token = current.set(observation) if observed else None
            started = time.monotonic()
            error = None
            pack = None
            try:
                with phase("runtime_prepare") if observed else nullcontext():
                    pack = await runtime.prepare(task, report, emit, journal, started + 15)
            except AgentError as failure:
                error = failure.code
            finally:
                elapsed = time.monotonic() - started
                if observed:
                    current.reset(token)
                if not recovery:
                    async with repo.transaction() as conn:
                        await conn.execute(
                            "UPDATE tasks SET status=? WHERE task_id=?", (archived["status"], task_id),
                        )

            if recovery:
                if pack is None or snapshot_hash(asdict(pack)) != previous[row["id"]]["context_sha256"]:
                    raise AssertionError(f"Restart did not reuse the committed snapshot for {row['id']}")
                previous[row["id"]]["recovery_seconds"] = elapsed
                if observed:
                    if any(item["kind"] == "inputs" for item in observation.storage):
                        raise AssertionError(f"Recovery read newer history for {row['id']}")
                    previous[row["id"]]["recovery_timing"] = observation.payload()
            else:
                context = asdict(pack) if pack else None
                previous[row["id"]] = {
                    "conversation": row["conversation"], "length": row["provenance"]["length"],
                    "turn_no": archived["turn_no"], "archive_status": archived["status"],
                    "archive_jct_seconds": row["jct_seconds"], "archive_snapshot_equal": context == row["context"],
                    "clarification_expected": row["clarify"], "error": error,
                    "context_sha256": snapshot_hash(context) if context else None,
                    "preparation_seconds": elapsed,
                }
                if observed:
                    previous[row["id"]]["timing"] = observation.payload()
    finally:
        await repo.close()


async def run(args):
    rows = frozen_turns(args.archive, args.frozen)
    config = read(args.archive / "app.json")
    settings = MemorySettings.model_validate(config["memory"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def count(request):
        payload = json.loads(request.content)
        if request.url.path != "/count" or "texts" not in payload:
            raise AssertionError("Replay attempted an operation other than text tokenization")
        return httpx.Response(200, json={
            "counts": [len(tokenizer.encode(text, add_special_tokens=False).ids)
                       for text in payload["texts"]],
        })

    class NoModel:
        settings = SimpleNamespace(sql_prompt_version=config["sql_prompt_version"])

        async def generate(self, *args, **kwargs):
            raise AssertionError("An archived zero-planning-call workload attempted generation")

    args.output.mkdir(parents=True, exist_ok=False)
    original, copy = args.archive / "tasks.sqlite", args.output / "state.sqlite"
    with closing(sqlite3.connect(original.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(copy)) as target:
            source.backup(target)

    results = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(count), base_url="http://tokenizer") as client:
        runtime = MemoryRuntime(NoModel(), MemoryResources(client), settings)
        for recovery in (False, True):
            await replay_repository(copy, rows, runtime, observed=args.observe, recovery=recovery, previous=results)

    receipt = {
        "arm": settings.policy, "observed": args.observe,
        "frozen_questions_sha256": digest(args.frozen / "questions.json"),
        "archive_state_sha256": digest(original), "tokenizer_sha256": digest(args.tokenizer),
        "rows": results,
    }
    (args.output / "replay.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "turns": len(results),
                      "snapshots_reused": sum("recovery_seconds" in row for row in results.values())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observe", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
