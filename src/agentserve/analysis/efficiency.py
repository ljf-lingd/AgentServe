"""Versioned offline cost and workflow evidence from one state database."""

from collections import defaultdict


def _phase_name(phase):
    if phase in {"knowledge", "knowledge_answer"}:
        return "knowledge"
    if phase in {"sql", "answer", "memory_plan", "memory_write"}:
        return phase
    return None


def _model_attempts(history, events):
    steps = {s["step_no"]: s["input"] for s in history["steps"] if s["kind"] == "model"}
    observed_phases = defaultdict(set)
    for event in events:
        payload = event["payload"]
        if event["type"] in {"MODEL_STARTED", "MODEL_COMPLETED", "MODEL_FAILED"} and (
            "attempt_id" in payload and "phase" in payload
        ):
            observed_phases[payload["attempt_id"]].add(_phase_name(payload["phase"]))

    unique = {a["attempt_id"]: a for a in history["attempts"] if a["step_no"] in steps}
    for attempt_id, attempt in unique.items():
        inputs = steps[attempt["step_no"]]
        phases = observed_phases[attempt_id]
        if inputs.get("purpose"):
            phases.add(_phase_name(inputs["purpose"]))
        elif isinstance(inputs.get("query"), bool):
            if inputs.get("json_schema") is not None:
                phases.add("knowledge")
            if inputs["query"]:
                phases.add("sql")
            elif inputs.get("json_schema") is None:
                phases.add("answer")
        phase = next(iter(phases)) if len(phases) == 1 else None
        raw_usage = attempt["usage"] or {}
        prompt, completion = raw_usage.get("prompt_tokens"), raw_usage.get("completion_tokens")
        fields = (prompt is not None) + (completion is not None)
        yield {
            "attempt_id": attempt_id,
            "step_no": attempt["step_no"],
            "attempt_no": attempt["attempt_no"],
            "status": attempt["status"],
            "phase": phase or "unknown_phase",
            "request_id_present": bool(attempt.get("request_id")),
            "outcome_unknown": bool(attempt.get("outcome_unknown")),
            "usage": attempt["usage"],
            "usage_status": ("unknown", "partial", "complete")[fields],
        }


def _usage_totals(attempts):
    usage = [a["usage"] or {} for a in attempts]
    prompt = sum(u.get("prompt_tokens") or 0 for u in usage)
    completion = sum(u.get("completion_tokens") or 0 for u in usage)
    return {
        "model_attempts": len(attempts),
        "attempts_with_request_id": sum(a["request_id_present"] for a in attempts),
        "model_retries": sum(a["attempt_no"] > 1 for a in attempts),
        "complete_usage_attempts": sum(a["usage_status"] == "complete" for a in attempts),
        "partial_usage_attempts": sum(a["usage_status"] == "partial" for a in attempts),
        "unknown_usage_attempts": sum(a["usage_status"] == "unknown" for a in attempts),
        "known_prompt_tokens": prompt,
        "known_completion_tokens": completion,
        "known_total_tokens": prompt + completion,
    }


def summarize(records, *, run_id, arm, block):
    """Join final workload snapshots and offline verdicts for one run/arm/block.

    Supply a row for every frozen target, including missing rows. A repeated POST
    can carry the same case ID. The last row for that case supplies its verdict.
    """
    submissions = []
    task_keys = {}
    task_records = {}
    for record in records:
        task = record.get("task") or {}
        report = task.get("report") or {}
        history = record.get("history")
        status = record["status"]
        task_id = record.get("task_id") or task.get("task_id")
        task_key = None
        if task_id is not None:
            task_key = task_keys.setdefault(task_id, f"T{len(task_keys) + 1}")
            if task_key not in task_records or history is not None:
                task_records[task_key] = record

        job = record.get("job") or {}
        case_id = record.get("case_id") or record.get("id") or job.get("id")
        if case_id is None:
            case_id = str(record["index"])
        expected = record.get("expected") or ("clarification" if record.get("clarify") else "sql")
        verdict = (record.get("evaluation") or {}).get("status", "not_evaluated")
        error_code = (task.get("error") or {}).get("code")
        pre_task_rejection = status == "REJECTED" and task_id is None
        if expected == "rejection":
            passed = pre_task_rejection and verdict == "correct"
        elif expected == "clarification":
            passed = (
                verdict == "correct"
                and error_code == "MEMORY_CONTEXT_REQUIRED"
                and not report.get("sql")
                and history is not None
                and all(step["kind"] != "sql" for step in history["steps"])
                and record.get("state_activated") is False
            )
        elif expected == "sql":
            passed = (
                status == "COMPLETED"
                and verdict == "correct"
                and bool(report.get("sql"))
                and not (report.get("query_result") or {}).get("truncated")
            )
        else:
            raise ValueError(f"Unknown target outcome: {expected!r}")
        submissions.append(
            {
                "case_id": case_id,
                "conversation": record.get("conversation"),
                "task": task_key,
                "status": status,
                "expected": expected,
                "evaluation": verdict,
                "sql_present": bool(report.get("sql")),
                "state_activated": record.get("state_activated"),
                "error_code": error_code,
                "passed": passed,
                "rejected_before_task": pre_task_rejection,
            }
        )

    tasks = {}
    budget_alerts = {}
    phase_attempts = defaultdict(list)
    for key, record in task_records.items():
        task = record.get("task") or {}
        task_report = task.get("report") or {}
        history, events = record.get("history"), record.get("events", [])
        attempts = list(_model_attempts(history, events)) if history is not None else []
        reused = {
            event["payload"]["step_no"]
            for event in events
            if event["type"] == "STEP_REUSED" and event["payload"]["kind"] == "model"
        }
        timing = next(
            (event["payload"]["memory_timing"] for event in reversed(events)
             if "memory_timing" in event["payload"]),
            {"status": "unknown"},
        )
        ended_at, created_at = task.get("ended_at"), task.get("created_at")
        repairs = task_report.get("sql_repairs")
        codes = (task.get("error") or {}).get("code")
        alerts = []
        if codes in {"MEMORY_CONTEXT_LIMIT", "MODEL_CONTEXT_LIMIT", "MODEL_BUDGET_EXHAUSTED",
                     "MODEL_RETRY_EXHAUSTED", "SQL_REPAIR_EXHAUSTED"}:
            alerts.append(codes)
        if repairs is not None and repairs > 1:
            alerts.append("repeated_sql_repair")
        if history is None or any(a["usage_status"] != "complete" for a in attempts):
            alerts.append("incomplete_usage")
        if alerts:
            budget_alerts[key] = alerts
        tasks[key] = {
            "history_available": history is not None,
            "status": record["status"],
            "route": record.get("route"),
            "turn_no": task.get("turn_no"),
            "sql_repairs": repairs,
            "reused_model_steps": sorted(reused),
            "attempts": attempts,
            "jct_seconds": ended_at - created_at
            if ended_at is not None and created_at is not None else None,
            "memory_timing": timing,
        }
        for attempt in attempts:
            phase_attempts[attempt["phase"]].append(attempt)

    targets = {row["case_id"]: row for row in submissions}.values()
    counts = {kind: {"n": 0, "passed": 0} for kind in ("sql", "clarification", "rejection")}
    sessions = defaultdict(list)
    for row in targets:
        count = counts[row["expected"]]
        count["n"] += 1
        count["passed"] += row["passed"]
        if row["conversation"] is not None and row["expected"] != "rejection":
            sessions[row["conversation"]].append(row["passed"])
    workflow = {key: counts["sql"][key] + counts["clarification"][key] for key in ("n", "passed")}

    cost = _usage_totals([a for task in tasks.values() for a in task["attempts"]])
    missing_history = sum(not t["history_available"] for t in tasks.values())
    known = cost["known_total_tokens"]
    timed_tasks = [key for key, task in tasks.items() if task["jct_seconds"] is not None]
    slowest_tasks = sorted(timed_tasks, key=lambda key: tasks[key]["jct_seconds"], reverse=True)[:10]
    return {
        "version": 1,
        "run_id": run_id,
        "arm": arm,
        "block": block,
        "submissions": submissions,
        "tasks": tasks,
        "budget_alerts": budget_alerts,
        "slowest_tasks": slowest_tasks,
        "by_phase": {phase: _usage_totals(attempts) for phase, attempts in phase_attempts.items()},
        "summary": {
            "submitted": sum(row["status"] != "MISSING" for row in submissions),
            "accepted_submissions": sum(r["accepted"] for r in records),
            "unique_tasks": len(tasks),
            "completed": sum(t["status"] == "COMPLETED" for t in tasks.values()),
            "rejected_before_task": sum(r["rejected_before_task"] for r in submissions),
            "tasks_without_history": missing_history,
            "workflow": workflow,
            "sessions": {
                "n": len(sessions),
                "passed": sum(all(turns) for turns in sessions.values()),
            },
            "sql": counts["sql"],
            "clarification": counts["clarification"],
            "expected_rejection": counts["rejection"],
            "sql_repairs": sum(t["sql_repairs"] or 0 for t in tasks.values()),
            "reused_model_steps": sum(len(t["reused_model_steps"]) for t in tasks.values()),
            **cost,
            "known_tokens_per_workflow_pass": known / workflow["passed"]
            if workflow["passed"]
            else None,
            "total_tokens": known
            if not (
                missing_history or cost["partial_usage_attempts"] or cost["unknown_usage_attempts"]
            )
            else None,
            "actual_cost": None,
        },
    }
