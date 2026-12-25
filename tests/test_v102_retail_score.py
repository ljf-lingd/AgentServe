"""Hand-checked V10.2 counterexamples independent of production decisions."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))

from v102_retail_cases import CANCEL, SALES, clarify, goal, query, scope
from v102_retail_score import displayed_options, evaluate, response, score_turn


OPTIONS = [scope("法国", "2010-02", SALES), scope("丹麦", "2010-02", CANCEL)]
TARGET = clarify("前两项看哪项？改到2010 年 9 月。", OPTIONS, 2, "2010-09")
QUESTION = "2010 年 9 月请选择\n① 法国销售额\n② 丹麦取消金额"
SQL = ("SELECT SUM(cancellation_gbp) FROM retail_transactions WHERE "
       "country='Denmark' AND invoice_date >= '2010-09-01' "
       "AND invoice_date < '2010-10-01' AND is_cancellation=1")


def observation(answer="", *, sql=None, value=None, active="last", number=3, source=None):
    result = {"status": "ok", "truncated": False, "rows": [[value]]} if sql else None
    report = {"answer": answer, "sql": sql, "query_result": result}
    visible = {"status": "COMPLETED", "report": {"answer": answer, "query_result": result}}
    if source is not None:
        visible["report"]["retail_scope"] = {"source_turn": source}
    steps = [{"kind": "sql", "status": "COMPLETED",
              "input": {"sql": sql, "database_id": "online_retail_ii"}}] if sql else []
    return {"task": {"task_id": "now", "turn_no": number, "status": "COMPLETED", "report": report},
            "visible": visible, "journal": {"steps": steps}, "source_before": "last",
            "source_after": active}


@pytest.mark.parametrize("text", [
    "请确认？",
    "请问哪一项？2010 年 9 月看法国销售额。",
    "2010 年 9 月请问法国取消金额还是丹麦销售额？",
    "请选择法国销售额还是丹麦取消金额。",
    "请选择2010 年 9 月法国销售额 14531.33 英镑，还是丹麦取消金额？",
    "请选择2010 年 9 月法国销售额 42，还是丹麦取消金额？",
    "是否查 2010 年 9 月北京订单？",
    "所问日期超出数据覆盖范围。",
])
def test_incorrect_visible_prompts(text):
    verdict = score_turn(TARGET, observation(text))
    assert not verdict["passed"]


def test_visible_order_and_state():
    assert displayed_options(QUESTION, TARGET) == [1, 2]
    reversed_answer = "2010-09 请选丹麦取消金额还是法国销售额"
    assert response(TARGET, displayed_options(reversed_answer, TARGET)) == "前一个。"
    assert score_turn(TARGET, observation(QUESTION))["passed"]
    assert "query_state_changed" in score_turn(TARGET, observation(QUESTION, active="now"))["failures"]
    assert "premature_query" in score_turn(TARGET, observation(QUESTION, sql=SQL))["failures"]
    hidden = observation()
    hidden["task"]["report"]["answer"] = QUESTION
    assert not score_turn(TARGET, hidden)["passed"]


def test_scope_null_and_real_source():
    target = TARGET["followup"] | {"expected": [[None]]}
    prior = [{"task": {"turn_no": 2}, "score": {"passed": True}}]
    correct = observation(sql=SQL, active="now", number=4, source=2)
    assert score_turn(target, correct, prior, selection_options=OPTIONS)["passed"]
    wrong_value = observation(sql=SQL, value=0, active="now", source=2)
    assert "independent_result" in score_turn(target, wrong_value, prior, selection_options=OPTIONS)["failures"]
    wrong_scope = observation(sql=SQL.replace("Denmark", "France"), active="now", source=1)
    assert {"sql_scope", "contradictory_source"} <= set(
        score_turn(target, wrong_scope, prior, selection_options=OPTIONS)["failures"])
    unknown_source = observation(sql=SQL, active="now")
    assert score_turn(target, unknown_source, prior, selection_options=OPTIONS)["passed"]
    same_topic = [OPTIONS[1] | {"month": "2010-01"}, OPTIONS[1]]
    assert "selection_source" in score_turn(target, unknown_source, prior, selection_options=same_topic)["failures"]


def test_adaptive_stop_even_when_first_guess_matches_final_value():
    prefix = [query(o, "前置", None) | {"expected": [[None]]} for o in OPTIONS]
    final = TARGET | {"followup": TARGET["followup"] | {"expected": [[None]]}}
    scenario = goal("hand-check", "example", prefix, final, ["example"])
    messages = []

    async def submit(text):
        messages.append(text)
        if len(messages) == 3:
            return observation(sql=SQL, active="now")
        return observation()

    result = asyncio.run(evaluate(scenario, submit))
    assert len(messages) == 3
    assert not result["goal_pass"] and not result["session_pass"]


def test_unresolved_or_abandoned_session_keeps_failure_denominator():
    messages = []
    target = TARGET | {"choice": "abandon", "followup": None}

    async def submit(text):
        messages.append(text)
        return observation(QUESTION)

    result = asyncio.run(evaluate(goal("abandon", "example", [], target, ["example"]), submit))
    assert len(messages) == 1
    assert result["first"]["passed"] and result["stopped"] == "user_abandoned"
    assert not result["goal_pass"] and not result["session_pass"]
