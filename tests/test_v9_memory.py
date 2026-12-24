import json
from copy import deepcopy

from agentserve.agents.sql_policy import intent_violations
from agentserve.config import MemorySettings
from agentserve.domain.models import TaskInput
from agentserve.memory.state import StateIntent, StatePolicy, _planner_messages
from agentserve.storage.memory import MemoryRepository
from agentserve.storage.repository import TaskRepository


async def test_exact_read_keeps_latest_guard_and_respects_session_cutoff(settings):
    repo = await TaskRepository.open(settings.state_database)
    try:
        async with repo.transaction() as conn:
            await conn.executemany("INSERT INTO sessions VALUES(?,?,?,?,?,?)", [
                (sid, "demo_orders", "policy", 100, 4, 9) for sid in ("own", "other")
            ])
            versions = [("first", "own", 1, "turn:1"), ("latest", "own", 3, "turn:3"),
                        ("future", "own", 6, "turn:1"), ("outside", "other", 1, "turn:1")]
            await conn.executemany(
                """INSERT INTO tasks(task_id,session_id,turn_no,input_json,status,created_at,deadline_at,config_json)
                   VALUES(?,?,?,'{}','RUNNING',100,200,'{}')""",
                [(tid, sid, turn) for tid, sid, turn, _ in versions] + [("probe", "own", 4)],
            )
            await conn.executemany("INSERT INTO memory_entries VALUES(?,?,?,?,?,'[]')", [
                (tid, sid, tid, turn, json.dumps({"entry_id": tid, "turn_no": turn,
                                                 "state": {"name": "shared", "version_id": version}}))
                for tid, sid, turn, version in versions
            ])
        store = MemoryRepository(repo)
        result = await store.inputs("probe", 0, named_version=("shared", "turn:1"))
        assert [entry["entry_id"] for entry in result["entries"]] == ["first", "latest"]
        assert result["cutoff_turn"] == 3 and result["revision"] == 4
        missing = await store.inputs("probe", 0, named_version=("shared", "turn:2"))
        assert [entry["entry_id"] for entry in missing["entries"]] == ["latest"]
        meta = await store.inputs("probe", 0, include_entries=False)
        assert meta == {"cutoff_turn": 3, "revision": 4, "accepted_at": 100, "recent": [], "entries": []}
    finally:
        await repo.close()


def test_projection_retains_unrepresented_evidence_and_does_not_rewrite_history():
    states = [
        {"name": "analysis", "version_id": "turn:1", "complete_order_intent": True,
         "original_question": "known original", "modification_questions": ["known modification"] * 9,
         "fields": {"date": {"value": ["2026-01-01", "2026-02-01"], "operator": "range"}},
         "removed_fields": ["status"], "based_on": "old-source"},
        {"name": "analysis", "version_id": "turn:2", "complete_order_intent": False,
         "original_question": "unrepresented condition", "modification_questions": ["preserve"] * 9,
         "fields": {}, "removed_fields": []},
    ]
    entries = [{"state": state, "turn_no": index} for index, state in enumerate(states, start=1)]
    original = deepcopy(states)
    baseline = json.loads(_planner_messages("continue", entries, "analysis", 100, False)[1]["content"])
    projected = json.loads(_planner_messages("continue", entries, "analysis", 100, True)[1]["content"])
    assert projected["catalogue"] == baseline["catalogue"]
    typed, verbatim = projected["relevant_states"]
    assert "original_question" not in typed and "modification_questions" not in typed
    assert {key: typed[key] for key in ("fields", "removed_fields", "based_on")} == {
        key: original[0][key] for key in ("fields", "removed_fields", "based_on")
    }
    assert verbatim == original[1] and states == original


async def test_fallback_uses_exact_latest_source_and_keeps_deleted_filter_evidence():
    entries = []
    for number in (1, 2):
        entries.append({"entry_id": f"source-{number}", "turn_no": number, "state": {
            "name": "自定义分析", "version_id": f"turn:{number}", "fields": {
                "metric": {"value": "订单笔数", "operator": "describe", "source_task_id": None},
            },
            "original_question": "订单笔数", "modification_questions": ["历史条件"] * 9,
            "removed_fields": ["status"], "changed_fields": [], "complete_order_intent": True,
        }})
    original = deepcopy(entries)
    task = TaskInput(database_id="demo_orders", question='恢复“自定义分析”的最新版本，只统计 order_id 为偶数的订单。')

    class Resources:
        async def count(self, text, deadline):
            return len(text)

    async def generate(messages, kind, purpose):
        content = json.loads(messages[1]["content"])
        assert content["resolved_reference"]["version_id"] == "turn:2"
        assert len(content["relevant_states"]) == 1
        return StateIntent(action="resume", name="自定义分析", version_id="turn:1")

    pack = await StatePolicy(on_demand=True).prepare(
        task, {"entries": entries, "accepted_at": 100, "revision": 2, "cutoff_turn": 2},
        generate, Resources(), MemorySettings(optimization="projected_history"), 100,
    )
    assert pack.source_ids == ["source-2"] and pack.plan["bound_reference"]
    assert "model_view" not in pack.plan and pack.plan["state"]["removed_fields"] == ["status"]
    assert entries == original


def test_removed_order_status_repair_only_when_the_typed_guard_applies():
    wrong = "SELECT count(*) FROM orders WHERE status != 'cancelled'"
    assert not intent_violations(wrong, "订单笔数")
    assert intent_violations(wrong, "订单笔数", unrestricted_status=True)
    assert not intent_violations("SELECT status, count(*) FROM orders GROUP BY status", "订单笔数",
                                 unrestricted_status=True)
