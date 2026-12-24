"""Hand-calculated V9.0 denominators on workload records and step receipts."""

from copy import deepcopy

import pytest

from agentserve.analysis import efficiency, metrics


def attempt(number, usage, *, step=0, retry=1, status="COMPLETED", request_id="reply"):
    return {
        "attempt_id": number,
        "step_no": step,
        "attempt_no": retry,
        "status": status,
        "request_id": request_id,
        "usage": usage,
        "outcome_unknown": status in {"FAILED", "INTERRUPTED"} and usage is None,
    }


def usage(prompt, completion):
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def record(case, *, steps=(), attempts=(), events=(), status="COMPLETED", correct=True):
    return {
        "index": ord(case) - ord("A"),
        "job": {"id": case},
        "accepted": True,
        "task_id": case,
        "status": status,
        "evaluation": {"status": "correct" if correct else "incorrect"},
        "task": {
            "status": status,
            "created_at": 10,
            "started_at": 11,
            "ended_at": 12,
            "error": None,
            "report": {"sql": "SELECT 1", "sql_repairs": 0},
        },
        "events": list(events),
        "history": {"steps": list(steps), "attempts": list(attempts)},
    }


def hand_calculated_records():
    model = {"step_no": 0, "kind": "model", "input": {"query": True}}
    direct = {"step_no": 1, "kind": "sql", "input": {}}
    a = record("A", steps=[direct], attempts=[attempt(1, None, step=1)])
    b = record(
        "B",
        steps=[model],
        attempts=[attempt(2, usage(100, 20))],
        events=[{"type": "STEP_REUSED", "payload": {"step_no": 0, "kind": "model"}}],
    )
    c = record(
        "C",
        steps=[model],
        attempts=[
            attempt(3, None, status="FAILED", request_id=None),
            attempt(4, usage(130, 10), retry=2),
        ],
    )
    d = record("D", steps=[model], attempts=[attempt(5, usage(90, 10))], correct=False)
    d["task"]["report"]["sql"] = "SELECT sales FROM monthly_sales WHERE country='Belgium'"
    e = record("E", status="FAILED")
    e.update(clarify=True, state_activated=False)
    e["task"].update(error={"code": "MEMORY_CONTEXT_REQUIRED"}, report={"sql": None})
    return [a, b, c, d, e]


def summarize(records):
    return efficiency.summarize(records, run_id="synthetic", arm="A-E", block="1")


def test_five_hand_calculated_cases_and_legacy_metrics():
    records = hand_calculated_records()
    result = summarize(records)
    assert result["version"] == 1
    assert [(r["case_id"], r["passed"]) for r in result["submissions"]] == [
        ("A", True),
        ("B", True),
        ("C", True),
        ("D", False),
        ("E", True),
    ]
    totals = result["summary"]
    assert totals["submitted"] == totals["unique_tasks"] == 5
    assert totals["completed"] == 4
    assert totals["workflow"] == {"n": 5, "passed": 4}
    assert totals["sql"] == {"n": 4, "passed": 3}
    assert totals["clarification"] == {"n": 1, "passed": 1}
    assert totals["model_attempts"] == 4
    assert totals["complete_usage_attempts"] == 3
    assert totals["unknown_usage_attempts"] == 1
    assert totals["known_prompt_tokens"] == 320
    assert totals["known_completion_tokens"] == 40
    assert totals["known_total_tokens"] == 360
    assert totals["known_tokens_per_workflow_pass"] == 90
    assert totals["total_tokens"] is None and totals["actual_cost"] is None
    assert totals["reused_model_steps"] == 1 and totals["model_retries"] == 1
    assert totals["sql_repairs"] == 0
    assert result["by_phase"]["sql"]["known_total_tokens"] == 360
    assert result["tasks"]["T4"]["attempts"][0]["usage"] == usage(90, 10)

    legacy = metrics.summarize({"records": records, "window_seconds": 10})
    assert legacy["known_prompt_tokens"] == 320 and legacy["known_completion_tokens"] == 40
    assert legacy["unknown_usage_attempts"] == 1 and legacy["completed_correct"] == 3
    assert legacy["correct_tasks_per_second"] == 0.3 and legacy["mean_jct_seconds"] == 2


def test_all_failed_and_zero_model_attempt_paths():
    a, _, _, d, e = hand_calculated_records()
    failed = summarize([d])["summary"]
    assert failed["workflow"] == {"n": 1, "passed": 0}
    assert failed["known_total_tokens"] == failed["total_tokens"] == 100
    assert failed["known_tokens_per_workflow_pass"] is None
    direct = summarize([a, e])["summary"]
    assert direct["model_attempts"] == direct["unknown_usage_attempts"] == 0
    assert direct["total_tokens"] == direct["known_tokens_per_workflow_pass"] == 0


def test_partial_usage_keeps_only_the_observed_side():
    b = hand_calculated_records()[1]
    b["history"]["attempts"][0]["usage"] = {"prompt_tokens": 17}
    totals = summarize([b])["summary"]
    assert totals["partial_usage_attempts"] == 1 and totals["unknown_usage_attempts"] == 0
    assert totals["known_prompt_tokens"] == totals["known_total_tokens"] == 17
    assert totals["known_completion_tokens"] == 0 and totals["total_tokens"] is None


def test_duplicate_events_and_idempotent_submissions_do_not_duplicate_cost():
    b = hand_calculated_records()[1]
    b["events"] *= 2
    duplicate = deepcopy(b)
    duplicate["index"] = 5
    totals = summarize([b, duplicate])["summary"]
    assert totals["submitted"] == 2 and totals["unique_tasks"] == 1
    assert totals["workflow"] == {"n": 1, "passed": 1}
    assert totals["model_attempts"] == totals["reused_model_steps"] == 1
    assert totals["total_tokens"] == 120


def test_cancel_before_commit_preserves_the_reserved_attempt_without_request_id():
    b = hand_calculated_records()[1]
    b["status"] = b["task"]["status"] = "CANCELLED"
    b["events"] = []
    b["history"]["attempts"] = [attempt(2, None, status="INTERRUPTED", request_id=None)]
    report = summarize([b])
    totals = report["summary"]
    assert totals["model_attempts"] == totals["unknown_usage_attempts"] == 1
    assert totals["attempts_with_request_id"] == totals["workflow"]["passed"] == 0
    assert totals["total_tokens"] is None
    assert report["tasks"]["T1"]["attempts"][0]["outcome_unknown"]


def test_missing_request_id_does_not_drop_known_usage():
    b = hand_calculated_records()[1]
    b["history"]["attempts"][0]["request_id"] = None
    totals = summarize([b])["summary"]
    assert totals["model_attempts"] == totals["complete_usage_attempts"] == 1
    assert totals["attempts_with_request_id"] == 0 and totals["total_tokens"] == 120


@pytest.mark.parametrize("activated", [True, None])
def test_clarification_requires_evidence_of_no_state_activation(activated):
    e = hand_calculated_records()[4]
    e["state_activated"] = activated
    assert summarize([e])["summary"]["clarification"] == {"n": 1, "passed": 0}


def test_expected_rejection_and_missing_ledger_remain_visible():
    a = hand_calculated_records()[0]
    del a["history"]
    rejected = record("F", status="REJECTED")
    rejected.update(accepted=False, task=None, task_id=None, expected="rejection")
    totals = summarize([a, rejected])["summary"]
    assert totals["workflow"] == {"n": 1, "passed": 1}
    assert totals["expected_rejection"] == {"n": 1, "passed": 1}
    assert totals["rejected_before_task"] == totals["tasks_without_history"] == 1
    assert totals["total_tokens"] is None


def test_missing_frozen_goal_remains_in_turn_and_conversation_denominators():
    a = hand_calculated_records()[0]
    a["conversation"] = "orders"
    missing = {
        "id": "F",
        "status": "MISSING",
        "task": None,
        "accepted": False,
        "conversation": "orders",
    }
    totals = summarize([a, missing])["summary"]
    assert totals["submitted"] == 1
    assert totals["workflow"] == {"n": 2, "passed": 1}
    assert totals["sessions"] == {"n": 1, "passed": 0}


def test_linked_phase_conflict_and_sql_repairs_are_visible():
    b = hand_calculated_records()[1]
    b["task"]["report"]["sql_repairs"] = 1
    b["events"].append(
        {
            "type": "MODEL_COMPLETED",
            "payload": {
                "attempt_id": 2,
                "phase": "knowledge_answer",
            },
        }
    )
    report = summarize([b])
    assert report["by_phase"]["unknown_phase"]["known_total_tokens"] == 120
    assert report["summary"]["sql_repairs"] == 1 and report["summary"]["model_retries"] == 0
    b["history"]["steps"][0]["input"] = {"query": False, "json_schema": {"title": "Answer"}}
    assert summarize([b])["by_phase"]["knowledge"]["model_attempts"] == 1
