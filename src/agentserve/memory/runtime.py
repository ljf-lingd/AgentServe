"""Application-owned context freezing and draft production; storage owns activation."""

import hashlib
import time
from dataclasses import asdict

from agentserve.agents.retail_followup import metric_change, month_change, monthly_count, monthly_sales
from agentserve.agents.retail_sql import RETAIL_DATABASE
from agentserve.agents.retail_topics import decide, topic_reference
from agentserve.domain.models import AgentError
from agentserve.memory.models import ContextPack, RetrievalPlan
from agentserve.memory.policy import pack_context, parse_output, policy_for
from agentserve.memory.state import independent_request
from agentserve.memory.state_rules import exact_order_reference
from agentserve.memory_timing import pack_ready, phase
from agentserve.storage.memory import MemoryRepository


ORDER_DATABASES = {"business_orders_v1", "demo_orders"}


class MemoryRuntime:
    def __init__(self, model, resources, settings):
        self.model, self.resources, self.settings = model, resources, settings
        self.policy = None if settings.policy == "window" else policy_for(settings.policy)

    def generator(self, report, emit, journal, deadline):
        async def generate(messages, response_type, purpose):
            reply = await self.model.generate(
                messages,
                query=False,
                max_tokens=self.settings.plan_max_tokens
                if purpose == "memory_plan"
                else self.settings.write_max_tokens,
                deadline=deadline,
                report=report,
                emit=emit,
                journal=journal,
                purpose=purpose,
                json_schema=response_type.model_json_schema(),
            )
            return parse_output(reply, response_type)

        return generate

    async def prepare(self, task, report, emit, journal, deadline):
        if journal is None:
            raise AgentError("SESSION_REQUIRES_API", "Persistent sessions must use the Task API")
        store = MemoryRepository(journal.store.tasks)
        generate = self.generator(report, emit, journal, deadline)
        saved = await store.context(report.task_id)
        if saved:
            pack = ContextPack(**saved)
            # Reopen the committed planning step to keep the durable journal cursor aligned.
            # Reuse does not perform another model request or read newer session history.
            if pack.planning_messages:
                await generate(
                    pack.planning_messages,
                    getattr(self.policy, "plan_type", RetrievalPlan),
                    "memory_plan",
                )
            pack_ready(pack, (pack.plan or {}).get("route", self.settings.policy), reused=True)
            await emit("MEMORY_CONTEXT_REUSED", {"cutoff_turn": pack.cutoff_turn})
            return pack
        recent = self.settings.recent_turns
        read_options = {}
        fallback_inputs = None
        if self.settings.optimization != "legacy":
            if not self.policy or (
                self.settings.policy == "state_on_demand" and task.database_id not in ORDER_DATABASES
            ):
                read_options = {"include_entries": False, "purpose": "recent_window"}
            elif self.settings.policy == "state_on_demand" and independent_request(task.question):
                recent = 0
                read_options = {"include_entries": False, "purpose": "independent"}
            elif self.settings.policy == "state_on_demand":
                reference = exact_order_reference(task.question)
                if reference:
                    _, name, version = reference
                    recent = 0
                    read_options = {"named_version": (name, version), "purpose": "named_version"}

                    async def fallback_inputs():
                        return await store.inputs(report.task_id, self.settings.recent_turns)

        inputs = await store.inputs(report.task_id, recent, **read_options)
        started = time.monotonic()
        if self.policy:
            policy_options = {"fallback_inputs": fallback_inputs} if fallback_inputs is not None else {}
            pack = await self.policy.prepare(
                task, inputs, generate, self.resources, self.settings, deadline, **policy_options,
            )
        else:
            pack = await pack_context(
                inputs, [], None, "window-v1", self.resources, self.settings, deadline
            )
            if self.model.settings.sql_prompt_version == "evidence_v22" and task.database_id in {
                "business_orders_v1",
                "demo_orders",
            }:
                from agentserve.memory.state import window_order_plan

                with phase("rule_parse"):
                    pack.plan = window_order_plan(task.question, inputs)
        retail = (task.database_id == RETAIL_DATABASE and task.mode in {None, "sql"}
                  and (pack.plan or {}).get("route") == "recent_window")
        decision = {}
        if retail and self.model.settings.retail_clarification:
            reference = topic_reference(task.question)
            last = inputs["recent"][-1] if inputs["recent"] else None
            pending = await store.retail_pending(report.task_id) if (
                last and last["status"] == "COMPLETED" and last["answer"] and not last["sql"]
            ) else None
            sources = []
            if reference and reference.bounds and (not pending or reference.latest or reference.pair):
                if reference.latest or all(t["status"] == "COMPLETED" for t in inputs["recent"]):
                    sources = await store.retail_topic_sources(report.task_id)
            decision = decide(task.question, reference, sources, pending)
            pack.plan.update(decision)
        if retail and self.model.settings.retail_followup and not decision:
            source = next((turn for turn in reversed(inputs["recent"])
                           if turn["status"] == "COMPLETED" and turn["sql"]), None)
            if source is None and (bounds := month_change(task.question, explicit_source=True)):
                source = await store.last_successful_query(report.task_id)
                compiled = monthly_sales(source["sql"], bounds) if source else None
                pack.plan["retail_recovery"] = {
                    "source_turn": source["turn_no"] if source else None,
                    "source_task_id": source["task_id"] if source else None,
                    "country": compiled[0] if compiled else None,
                    "bounds": bounds,
                    "sql": compiled[1] if compiled else None,
                }
            elif source and (measure := metric_change(task.question)):
                compiled = monthly_count(source["sql"], measure)
                if compiled:
                    country, bounds, sql = compiled
                    pack.plan["retail_metric_change"] = {
                        "source_turn": source["turn_no"], "source_task_id": source["task_id"],
                        "country": country, "bounds": bounds, "measure": measure, "sql": sql,
                    }
        await store.save_context(report.task_id, journal.version, asdict(pack))
        pack_ready(pack, (pack.plan or {}).get("route", self.settings.policy))
        await emit(
            "MEMORY_PREPARED",
            {"client_seconds": time.monotonic() - started, "tokens": pack.token_count},
        )
        return pack

    async def encode(self, task, report, pack, emit, journal, deadline):
        if not self.policy:
            return []
        if pack.plan and pack.plan.get("route") == "recent_window":
            await emit(
                "MEMORY_WRITE_SKIPPED",
                {"reason": "unsupported_state_schema_recent_window", "raw_task_persisted": True},
            )
            return []
        started = time.monotonic()
        # No result rows: old revenue must never become an authoritative current answer.
        observation = {
            "question": task.question,
            "observed_sql": report.sql,
            "answer_is_unverified": True,
            "turn_no": pack.cutoff_turn + 1,
        }
        encoded = await self.policy.encode(
            observation, pack, self.generator(report, emit, journal, deadline)
        )
        if not encoded.entries:
            raise AgentError(
                "MEMORY_PROTOCOL_ERROR", "Writer returned no memory for a completed query"
            )
        if self.settings.policy in {"state", "state_on_demand"}:
            vectors = [[] for e in encoded.entries]
            for entry in encoded.entries:
                for field in entry.state["fields"].values():
                    if field["source_task_id"] is None:
                        field["source_task_id"] = report.task_id
        else:
            vectors = await self.resources.embed(
                [e.text for e in encoded.entries], query=False, deadline=deadline
            )
        drafts = []
        for index, (entry, vector) in enumerate(zip(encoded.entries, vectors, strict=True)):
            drafts.append(
                {
                    **entry.model_dump(),
                    "entry_id": hashlib.sha256(
                        f"{report.task_id}:{index}:{pack.policy_version}".encode()
                    ).hexdigest()[:24],
                    "task_id": report.task_id,
                    "turn_no": pack.cutoff_turn + 1,
                    "observed_sql": report.sql,
                    "source_ids": pack.source_ids,
                    "update_of": pack.plan["target_id"]
                    if self.policy.condition_updates
                    and pack.plan
                    and pack.plan["action"] == "refine"
                    else None,
                    "reference_to": pack.plan["target_id"] if pack.plan else None,
                    "vector": vector,
                }
            )
        await emit(
            "MEMORY_DRAFT_READY",
            {"count": len(drafts), "client_seconds": time.monotonic() - started},
        )
        return drafts
