"""Session and memory persistence, using the task repository's sole transaction owner."""

import json
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from agentserve.domain.models import AgentError, TaskStateError
from agentserve.memory_timing import measure, storage_operation
from agentserve.storage.repository import TaskRepository


class MemoryRepository:
    def __init__(self, tasks: TaskRepository):
        self.tasks = tasks

    @asynccontextmanager
    async def _read_lock(self, phases):
        with measure(phases, "lock_wait"):
            await self.tasks.lock.acquire()
        try:
            with measure(phases, "fetch"):
                yield self.tasks.connection
        finally:
            self.tasks.lock.release()

    async def create_session(
        self, database_id: str, policy_identity: str, *, owner_id: str | None = None
    ) -> dict:
        session = {
            "session_id": uuid4().hex,
            "database_id": database_id,
            "policy_identity": policy_identity,
            "created_at": time.time(),
        }
        async with self.tasks.transaction() as conn:
            await conn.execute(
                "INSERT INTO sessions(session_id,database_id,policy_identity,created_at) VALUES(?,?,?,?)",
                tuple(session.values()),
            )
            if owner_id is not None:
                await conn.execute(
                    "INSERT INTO session_owners VALUES (?,?)", (session["session_id"], owner_id)
                )
        return session

    async def history(
        self, session_id: str, *, after_turn: int = 0, limit: int = 50, full: bool = False
    ) -> list[dict]:
        async with self.tasks.lock:
            exists = await self.tasks.connection.execute_fetchall(
                "SELECT 1 FROM sessions WHERE session_id=?", (session_id,)
            )
            if not exists:
                raise AgentError("SESSION_NOT_FOUND", "No session with this ID")
            rows = await self.tasks.connection.execute_fetchall(
                "SELECT * FROM tasks WHERE session_id=? AND turn_no>? ORDER BY turn_no LIMIT ?",
                (session_id, after_turn, limit),
            )
        decode = self.tasks.decode_task if full else self._turn
        return [decode(row) for row in rows]

    @staticmethod
    def _turn(row) -> dict:
        report = json.loads(row["report_json"] or "null")
        return {
            "task_id": row["task_id"],
            "turn_no": row["turn_no"],
            "status": row["status"],
            "question": json.loads(row["input_json"])["question"],
            "sql": report["sql"] if report else None,
            "answer": report["answer"] if report else None,
            "created_at": row["created_at"],
            "error": json.loads(row["error_json"] or "null"),
        }

    async def last_successful_query(self, task_id: str) -> dict | None:
        with storage_operation("last_successful_query", "retail_month") as observation:
            phases = observation["phases"] if observation is not None else None
            async with self._read_lock(phases) as conn:
                rows = await conn.execute_fetchall(
                    """SELECT prior.task_id, prior.turn_no, json_extract(prior.report_json,'$.sql') AS sql
                       FROM tasks AS current JOIN tasks AS prior
                         ON prior.session_id=current.session_id AND prior.turn_no<current.turn_no
                        AND json_extract(prior.input_json,'$.database_id')=json_extract(current.input_json,'$.database_id')
                       WHERE current.task_id=? AND prior.status='COMPLETED'
                         AND json_extract(prior.report_json,'$.query_result.status')='ok'
                         AND json_extract(prior.report_json,'$.sql')<>''
                       ORDER BY prior.turn_no DESC LIMIT 1""", (task_id,),
                )
            if observation is not None:
                observation.update(recent_rows=len(rows), returned_json_bytes=len(rows[0]["sql"].encode()) if rows else 0)
            return dict(rows[0]) if rows else None

    async def retail_topic_sources(self, task_id: str) -> list[dict]:
        async with self.tasks.lock:
            rows = await self.tasks.connection.execute_fetchall(
                """SELECT p.task_id, p.turn_no, json_extract(p.report_json,'$.sql') AS sql,
                          json_extract(p.report_json,'$.query_result.status')='ok'
                          AND json_extract(p.report_json,'$.query_result.truncated')=0 AS verified
                   FROM tasks cur JOIN tasks p ON cur.session_id=p.session_id AND p.turn_no<cur.turn_no
                   AND json_extract(cur.input_json,'$.database_id')=json_extract(p.input_json,'$.database_id')
                   WHERE cur.task_id=? AND p.status='COMPLETED'
                   AND EXISTS (SELECT 1 FROM steps s WHERE s.task_id=p.task_id AND s.kind='sql'
                               AND s.status='COMPLETED'
                               AND json_extract(s.input_json,'$.sql')=json_extract(p.report_json,'$.sql'))
                   ORDER BY p.turn_no DESC LIMIT 2""",
                (task_id,),
            )
        return [dict(row) for row in reversed(rows)]

    async def retail_pending(self, task_id: str) -> dict | None:
        async with self.tasks.lock:
            rows = await self.tasks.connection.execute_fetchall(
                """SELECT json_extract(p.report_json,'$.memory_context.plan.retail_prompt.pending')
                   FROM tasks cur JOIN tasks p ON p.session_id=cur.session_id AND p.turn_no=cur.turn_no-1
                   AND json_extract(cur.input_json,'$.database_id')=json_extract(p.input_json,'$.database_id')
                   WHERE cur.task_id=? AND p.status='COMPLETED'
                   AND json_extract(p.report_json,'$.answer_source')='workbench'
                   AND json_extract(p.report_json,'$.sql') IS NULL""",
                (task_id,),
            )
        return json.loads(rows[0][0]) if rows and rows[0][0] is not None else None

    async def inputs(
        self, task_id: str, recent_turns: int, *, purpose="runtime", include_entries=True,
        named_version: tuple[str, str] | None = None,
    ) -> dict:
        with storage_operation("inputs", purpose) as observation:
            return await self._inputs(task_id, recent_turns, include_entries, named_version, observation)

    async def _inputs(self, task_id, recent_turns, include_entries, named_version, observation):
        phases = observation["phases"] if observation is not None else None
        async with self._read_lock(phases) as conn:
            row = (
                await conn.execute_fetchall(
                    "SELECT session_id,turn_no,created_at FROM tasks WHERE task_id=?", (task_id,)
                )
            )[0]
            session = (
                await conn.execute_fetchall(
                    "SELECT revision FROM sessions WHERE session_id=?", (row["session_id"],)
                )
            )[0]
            bounds = (row["session_id"], row["turn_no"])
            recent = []
            if recent_turns:
                recent = await conn.execute_fetchall(
                    """SELECT * FROM tasks WHERE session_id=? AND turn_no<?
                    AND status IN ('COMPLETED','FAILED','CANCELLED') ORDER BY turn_no DESC LIMIT ?""",
                    (*bounds, recent_turns),
                )
            entries = []
            if named_version is not None:
                name, version = named_version
                entries = await conn.execute_fetchall(
                    """SELECT * FROM memory_entries WHERE session_id=? AND turn_no<?
                    AND json_extract(entry_json,'$.state.name')=?
                    ORDER BY turn_no DESC,entry_id DESC LIMIT 1""", (*bounds, name),
                )
                if version == "original":
                    entries += await conn.execute_fetchall(
                        """SELECT * FROM memory_entries WHERE session_id=? AND turn_no<?
                        AND json_extract(entry_json,'$.state.name')=?
                        ORDER BY turn_no,entry_id LIMIT 1""", (*bounds, name),
                    )
                elif version != "latest":
                    entries += await conn.execute_fetchall(
                        """SELECT * FROM memory_entries WHERE session_id=? AND turn_no<?
                        AND json_extract(entry_json,'$.state.name')=?
                        AND json_extract(entry_json,'$.state.version_id')=?
                        ORDER BY turn_no DESC,entry_id DESC LIMIT 1""", (*bounds, name, version),
                    )
            elif include_entries:
                entries = await conn.execute_fetchall(
                    "SELECT * FROM memory_entries WHERE session_id=? AND turn_no<? ORDER BY turn_no,entry_id",
                    bounds,
                )
        if observation is not None:
            observation.update(
                recent_rows=len(recent), entry_rows=len(entries),
                returned_json_bytes=sum(
                    len(value.encode("utf-8"))
                    for rows in (recent, entries)
                    for result in rows
                    for name in result.keys()
                    if name.endswith("_json") and (value := result[name]) is not None
                ),
            )
        with measure(phases, "decode"):
            if named_version is not None:
                unique_entries = {entry["entry_id"]: entry for entry in entries}
                entries = sorted(unique_entries.values(), key=lambda e: (e["turn_no"], e["entry_id"]))
            return {
                "cutoff_turn": row["turn_no"] - 1,
                "revision": session["revision"],
                "accepted_at": row["created_at"],
                "recent": [self._turn(r) for r in reversed(recent)],
                "entries": [
                    {**json.loads(e["entry_json"]), "vector": json.loads(e["vector_json"])}
                    for e in entries
                ],
            }

    async def context(self, task_id: str, *, purpose="runtime") -> dict | None:
        with storage_operation("context_lookup", purpose) as observation:
            phases = observation["phases"] if observation is not None else None
            async with self._read_lock(phases) as conn:
                rows = await conn.execute_fetchall(
                    "SELECT context_json FROM memory_contexts WHERE task_id=?", (task_id,)
                )
            if observation is not None:
                observation.update(
                    hit=bool(rows), returned_json_bytes=len(rows[0][0].encode("utf-8")) if rows else 0,
                )
            if rows:
                with measure(phases, "decode"):
                    return json.loads(rows[0][0])

    async def save_context(self, task_id: str, version: int, context: dict, *, purpose="runtime") -> None:
        with storage_operation("context_save", purpose):
            await self._save_context(task_id, version, context)

    async def _save_context(self, task_id, version, context):
        async with self.tasks.transaction() as conn:
            rows = await conn.execute_fetchall(
                "SELECT status,version FROM tasks WHERE task_id=?", (task_id,)
            )
            if not rows or rows[0]["status"] != "RUNNING" or rows[0]["version"] != version:
                raise TaskStateError("STALE_COMMIT", "Task changed before context commit")
            await conn.execute(
                "INSERT INTO memory_contexts VALUES(?,?)",
                (
                    task_id,
                    json.dumps(context, ensure_ascii=False),
                ),
            )
            await self.tasks._event(
                conn,
                task_id,
                "MEMORY_CONTEXT_COMMITTED",
                {
                    "cutoff_turn": context["cutoff_turn"],
                    "source_ids": context["source_ids"],
                    "token_count": context["token_count"],
                    "policy_version": context["policy_version"],
                },
            )
