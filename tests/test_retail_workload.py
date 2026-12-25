"""Small test suite that distinguishes common incorrect retail SQL."""

import asyncio
import hashlib
import json
import runpy
import sqlite3
from pathlib import Path

import httpx
import pytest
from conftest import completion
from test_memory import resources
from test_recovery import ProcessCrash
from test_task_api import terminal

from agentserve.agents.retail_followup import metric_change, month_change, monthly_count, monthly_sales
from agentserve.agents.retail_sql import (
    RETAIL_DATABASE,
    bind_retail_customer_count,
    use_retail_date_index,
)
from agentserve.api.app import create_app
from agentserve.config import MemorySettings, WorkbenchDataset
from agentserve.storage.memory import MemoryRepository

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = runpy.run_path(str(ROOT / "scripts/setup/prepare_online_retail_ii.py"))


RETAIL_SEED = (
    "SELECT ROUND(SUM(sales_gbp), 6) AS sales_gbp FROM retail_transactions "
    "WHERE (invoice_date >= '2011-10-01' AND invoice_date < '2011-11-01') "
    "AND country = 'Netherlands' AND is_cancellation = 0"
)
RETAIL_RESUME = "按最近一次成功查询的分析，统计期间换成 2011 年 11 月。"
RETAIL_AMBIGUOUS = "前述两项里那一项改到 2011 年 11 月。"
RETAIL_CANCEL = (
    "SELECT ROUND(SUM(cancellation_gbp), 6) AS cancellation_gbp FROM retail_transactions "
    "WHERE invoice_date >= '2011-10-01' AND invoice_date < '2011-11-01' "
    "AND country = 'Denmark' AND is_cancellation=1"
)
ORIGIN = "http://127.0.0.1"


@pytest.fixture
def retail_followup_settings(settings):
    database = settings.databases.pop("demo_orders")
    settings.databases[RETAIL_DATABASE] = database
    settings.answer_style = "evidence_direct_v5"
    settings.retail_followup = True
    settings.memory = MemorySettings(policy="state_on_demand", optimization="projected_history",
                                     resources_identity="test-pinned")
    database.workbench = WorkbenchDataset(
        label="UCI 零售", first_date="2009-12-01", last_date="2011-12-09", currency="GBP",
        modes=("sql",), data_description="零售交易", rule_description="英镑销售额",
        query_examples=(), rule_examples=(),
    )
    schema = SCHEMA["SCHEMA"] + SCHEMA["VIEW"]
    database.schema_path.write_text(schema, encoding="utf-8")
    with sqlite3.connect(database.path) as conn:
        conn.executescript(schema)
        conn.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,quantity,
               invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,'1','sku',?, ?,1000000,'A','Netherlands')""",
            [(1, 3, "2011-10-05"), (2, 7, "2011-11-05")],
        )
    return settings


def retail_workbench(settings, model, hook=None):
    return create_app(settings, web_mode="demo", model_transport=httpx.MockTransport(model),
                      resource_transport=httpx.MockTransport(resources), step_hook=hook)


def retail_client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url=ORIGIN, headers={"Origin": ORIGIN})


async def retail_session(client):
    return (await client.post("/sessions", json={"database_id": RETAIL_DATABASE})).raise_for_status().json()["session_id"]


async def retail_submit(client, session_id, question):
    response = await client.post("/tasks", json={"database_id": RETAIL_DATABASE, "session_id": session_id,
                                                 "mode": "sql", "question": question})
    return response.raise_for_status().json()["task_id"]


@pytest.mark.parametrize("choice", ["前一个。", "后一个。", "后一个，改成2011 年 10 月。"])
async def test_retail_topic_outlives_application_restart(retail_followup_settings, choice):
    settings = retail_followup_settings
    settings.retail_clarification = True
    with sqlite3.connect(settings.databases[RETAIL_DATABASE].path) as conn:
        conn.execute(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,quantity,
               invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',3,'C7','sku',-5,'2011-10-05',1000000,'B','Denmark')"""
        )
    prompts = []

    def model(request):
        question = json.loads(request.content)["messages"][-1]["content"]
        prompts.append(question)
        sql = RETAIL_CANCEL if "丹麦" in question else RETAIL_SEED
        return httpx.Response(200, json=completion(sql=sql))

    app = retail_workbench(settings, model)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        session = await retail_session(client)
        first = await terminal(client, await retail_submit(client, session, "荷兰 2011 年 10 月销售额"))
        second = await terminal(client, await retail_submit(client, session, "第二项单列丹麦的 2011 年 10 月取消金额"))
        prompt_id = await retail_submit(client, session, RETAIL_AMBIGUOUS)
        prompt = await terminal(client, prompt_id)
        assert "① 荷兰的销售额" in prompt["report"]["answer"]
        assert "② 丹麦的取消金额" in prompt["report"]["answer"]
        assert prompt["report"]["query_result"] is None
        assert not (await app.state.tasks.dispatcher.steps.history(prompt_id))["steps"]
        source = await MemoryRepository(app.state.tasks.repository).last_successful_query(prompt_id)
        assert source["task_id"] == second["task_id"] != first["task_id"]

    app = retail_workbench(settings, model)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        isolated = await terminal(client, await retail_submit(client, await retail_session(client), choice))
        assert isolated["report"]["query_result"] is None
        resumed = await terminal(client, await retail_submit(client, session, choice))
        if choice.startswith("前"):
            assert resumed["report"]["query_result"]["rows"] == [[7]]
            assert resumed["report"]["retail_scope"]["source_turn"] == 1
        elif "改成" in choice:
            assert resumed["report"]["query_result"]["rows"] == [[5]]
            assert resumed["report"]["retail_scope"] == {"source_turn": 2, "country": "Denmark", "month": "2011-10"}
        else:
            assert resumed["report"]["query_result"]["rows"] == [[None]]
            assert "未查到符合条件的取消金额记录" in resumed["report"]["answer"]
            assert resumed["report"]["retail_scope"]["source_turn"] == 2
        stale = await terminal(client, await retail_submit(client, session, "前一个。"))
        assert stale["report"]["query_result"] is None
    assert len(prompts) == 2


@pytest.mark.parametrize("cancel", [False, True])
async def test_retail_topic_frozen_choice_after_sql_interruption(retail_followup_settings, cancel):
    settings = retail_followup_settings
    settings.retail_clarification = True
    selected = asyncio.Event()
    paused = asyncio.Event()
    requests = []

    def model(request):
        question = json.loads(request.content)["messages"][-1]["content"]
        requests.append(question)
        return httpx.Response(200, json=completion(sql=RETAIL_CANCEL if "丹麦" in question else RETAIL_SEED))

    async def hook(stage, task_id, step_number, kind):
        if selected.is_set() and (stage, step_number, kind) == ("after_execute", 0, "sql"):
            paused.set()
            if cancel:
                await asyncio.Event().wait()
            raise ProcessCrash()

    app = retail_workbench(settings, model, hook)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        session = await retail_session(client)
        await terminal(client, await retail_submit(client, session, "荷兰 2011 年 10 月销售额"))
        second = await terminal(client, await retail_submit(client, session, "丹麦 2011 年 10 月取消金额"))
        await terminal(client, await retail_submit(client, session, RETAIL_AMBIGUOUS))
        selected.set()
        body = {"database_id": RETAIL_DATABASE, "session_id": session, "mode": "sql", "question": "前一个。"}
        headers = {"Idempotency-Key": "same-choice"}
        task = (await client.post("/tasks", json=body, headers=headers)).raise_for_status().json()
        task_id = task["task_id"]
        repeated = (await client.post("/tasks", json=body, headers=headers)).raise_for_status().json()
        assert repeated["task_id"] == task_id
        async with asyncio.timeout(5):
            await paused.wait()
        if cancel:
            stopped = (await client.post(f"/tasks/{task_id}/cancel")).raise_for_status().json()
            assert stopped["status"] == "CANCELLED"

    app = retail_workbench(settings, model)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        chosen = await terminal(client, task_id)
        if cancel:
            assert chosen["status"] == "CANCELLED"
            unrelated_id = await retail_submit(client, session, "前一个。")
            unrelated = await terminal(client, unrelated_id)
            assert unrelated["report"]["query_result"] is None
            retained = await MemoryRepository(app.state.tasks.repository).last_successful_query(unrelated_id)
            assert retained["task_id"] == second["task_id"]
        else:
            assert chosen["report"]["query_result"]["rows"] == [[7]]
            assert chosen["report"]["retail_scope"]["source_turn"] == 1
            steps = await app.state.tasks.dispatcher.steps.history(task_id)
            assert [attempt["status"] for attempt in steps["attempts"]] == ["INTERRUPTED", "COMPLETED"]
            events = await app.state.tasks.repository.events(task_id)
            assert any(event["type"] == "MEMORY_CONTEXT_REUSED" for event in events)
    assert len(requests) == 2


async def test_retail_paired_runner_counts_different_closed_loop_lengths(
    retail_followup_settings, tmp_path, monkeypatch,
):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/experiments"))
    from run_v102_retail import compare, execute
    from v102_retail_cases import CANCEL, SALES, clarify, goal, query, scope

    settings = retail_followup_settings
    first_scope = scope("荷兰", "2011-10", SALES)
    second_scope = scope("丹麦", "2011-10", CANCEL)
    first = query(first_scope, "荷兰 2011 年 10 月销售额") | {"expected": [[3]]}
    second = query(second_scope, "丹麦 2011 年 10 月取消金额") | {"expected": [[None]]}
    target = clarify(RETAIL_AMBIGUOUS, [first_scope, second_scope], 1, "2011-11")
    target["followup"]["expected"] = [[7]]
    pair = goal("test-goal", "two_topics", [first, second], target, ["test"])
    warmup = goal("warmup", "warmup", [], first, ["test"])

    class Trace(httpx.MockTransport):
        def __init__(self):
            self.calls = []
            super().__init__(self.reply)

        def reply(self, request):
            question = json.loads(request.content)["messages"][-1]["content"]
            payload = completion(sql=RETAIL_CANCEL if "丹麦" in question else RETAIL_SEED)
            payload["id"] = f"mock-{len(self.calls)}"
            payload["usage"] = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
            self.calls.append({"request_id": payload["id"], "usage": payload["usage"],
                               "sam_enabled": False, "http_seconds": 0})
            return httpx.Response(200, json=payload)

    outputs = {}
    for arm, enabled in (("baseline", False), ("candidate", True)):
        settings.retail_clarification = enabled
        directory = tmp_path / arm
        directory.mkdir()
        settings.state_database = directory / "tasks.sqlite"
        outputs[arm], receipt = await execute(
            settings, [pair], warmup, directory, transport=Trace(),
            resource_transport=httpx.MockTransport(resources),
        )
        assert receipt["turns"] == (4 if enabled else 3)
        assert receipt["requests"] == receipt["linked_requests"] == (2 if enabled else 3)
        assert receipt["tokens_per"]["goal"] == (24 if enabled else None)
    assert compare(outputs)["automatic_quality_gate"]


@pytest.mark.parametrize("foreign_scope", [" OR country = 'France'", " AND customer_id IS NOT NULL", " GROUP BY country"])
def test_retail_recovery_protects_other_sql_shapes(foreign_scope):
    bounds = month_change(RETAIL_RESUME, explicit_source=True)
    assert bounds == ("2011-11-01", "2011-12-01")
    assert monthly_sales(RETAIL_SEED + foreign_scope, bounds) is None
    assert monthly_count(RETAIL_SEED + foreign_scope, "buyers") is None
    assert month_change(RETAIL_RESUME + "改成法国。", explicit_source=True) is None
    assert metric_change("原有范围，销售发票数，只看有客户 ID 的。") is None


async def test_retail_metric_switch_rebuilds_metric_specific_predicates(retail_followup_settings):
    settings = retail_followup_settings
    with sqlite3.connect(settings.databases[RETAIL_DATABASE].path) as conn:
        conn.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,quantity,
               invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,?, 'sku',?, '2011-10-05',1000000,?, 'Netherlands')""",
            [(3, "2", 1, None), (4, "3", 2, None), (5, "C4", -1, "B")],
        )
    prompts = []

    def model(request):
        prompts.append(json.loads(request.content)["messages"][-1]["content"])
        return httpx.Response(200, json=completion(sql=RETAIL_SEED))

    app = retail_workbench(settings, model)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        session = await retail_session(client)
        await terminal(client, await retail_submit(client, session, "荷兰 2011 年 10 月销售额"))
        buyers = await terminal(client, await retail_submit(client, session, "同样条件，改查有 ID 的去重客户数。"))
        invoices = await terminal(client, await retail_submit(client, session, "同样条件，改查销售发票数。"))
        assert buyers["report"]["query_result"]["rows"] == [[2]]
        assert invoices["report"]["query_result"]["rows"] == [[3]]
        assert invoices["report"]["retail_scope"] == {
            "source_turn": 2, "country": "Netherlands", "month": "2011-10",
        }
        assert "单位为位" in buyers["report"]["answer"] and "单位为笔" in invoices["report"]["answer"]
        for row, source_turn in ((buyers, 1), (invoices, 2)):
            task = await app.state.tasks.get(row["task_id"])
            assert task["report"]["memory_context"]["plan"]["retail_metric_change"]["source_turn"] == source_turn
    assert len(prompts) == 1


@pytest.mark.parametrize("rollback", [False, True])
async def test_retail_recovery_after_cancel_and_restart(retail_followup_settings, rollback):
    settings = retail_followup_settings
    crash = asyncio.Event()
    model_started = asyncio.Event()
    hold = asyncio.Event()
    calls = []

    async def model(request):
        question = json.loads(request.content)["messages"][-1]["content"]
        calls.append(question)
        if question == "这个月改看法国。":
            model_started.set()
            await hold.wait()
        return httpx.Response(200, json=completion(sql=RETAIL_SEED))

    async def hook(stage, _task_id, step, kind):
        if (stage, step, kind) == ("after_execute", 0, "sql"):
            crash.set()
            raise ProcessCrash()

    app = retail_workbench(settings, model, hook)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        session = await retail_session(client)
        original = await terminal(client, await retail_submit(client, session, "荷兰 2011 年 10 月销售额"))
        assert original["report"]["query_result"]["rows"] == [[3]]
        absent = await terminal(client, await retail_submit(client, await retail_session(client), RETAIL_RESUME))
        assert "哪个国家" in absent["report"]["answer"]
        assert absent["report"]["query_result"] is None
        cancelled_id = await retail_submit(client, session, "这个月改看法国。")
        async with asyncio.timeout(5):
            await model_started.wait()
        cancelled = (await client.post(f"/tasks/{cancelled_id}/cancel")).raise_for_status().json()
        assert cancelled["status"] == "CANCELLED"
        covered = await terminal(client, await retail_submit(client, session, "再把时间改到 2012 年 3 月，其他都保留。"))
        assert "超出数据覆盖范围" in covered["report"]["answer"]
        assert covered["report"]["query_result"] is None
        target = await retail_submit(client, session, RETAIL_RESUME)
        async with asyncio.timeout(5):
            await crash.wait()

    settings.retail_followup = not rollback
    app = retail_workbench(settings, model)
    async with app.router.lifespan_context(app), retail_client(app) as client:
        row = await terminal(client, target)
        assert (await client.get(f"/tasks/{cancelled_id}")).json()["status"] == "CANCELLED"
        data = await app.state.tasks.get(target)
        if rollback:
            assert data["error"]["code"] == "CONFIG_CHANGED"
            ordinary = await terminal(client, await retail_submit(client, session, "荷兰 2011 年 10 月销售额"))
            assert ordinary["report"]["query_result"]["rows"] == [[3]]
        else:
            assert row["report"]["query_result"]["rows"] == [[7]]
            assert "第 1 轮" in row["report"]["answer"] and "GBP" in row["report"]["answer"]
            events = await app.state.tasks.repository.events(target)
            assert any(event["type"] == "MEMORY_CONTEXT_REUSED" for event in events)
            assert data["report"]["memory_context"]["plan"]["retail_recovery"]["source_turn"] == 1
            ledger = await app.state.tasks.dispatcher.steps.history(target)
            assert [step["kind"] for step in ledger["steps"]] == ["sql"]
            assert [a["status"] for a in ledger["attempts"]] == ["INTERRUPTED", "COMPLETED"]
        assert RETAIL_RESUME not in calls


def test_retail_view_distinguishes_invoice_grain_and_adjustments():
    with sqlite3.connect(":memory:") as db:
        db.executescript(SCHEMA["SCHEMA"] + SCHEMA["VIEW"])
        db.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,
               quantity,invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,?,'sku',?,'2011-11-15',?,?,'Germany')""",
            [(1, "1", 2, 1_250_000, None), (2, "1", 1, 2_000_000, "A"),
             (3, "C2", -2, 3_000_000, "A"), (4, "C2", -1, 500_000, "A"),
             (5, "c3", 1, 7_000_000, "B"), (6, "4", -1, 9_000_000, None),
             (7, "5", 1, 0, "B")],
        )
        assert db.execute(
            "SELECT sum(sales_gbp),sum(cancellation_gbp),count(DISTINCT customer_id) FROM retail_transactions"
        ).fetchone() == (4.5, 6.5, 2)
        assert db.execute(
            "SELECT count(DISTINCT invoice),count(*) FROM retail_transactions WHERE is_cancellation = 1"
        ).fetchone() == (2, 3)


@pytest.mark.parametrize(("predicate", "expected"), [
    ("strftime('%Y-%m', r.invoice_date) = '2010-12'", "(r.invoice_date >= '2010-12-01' AND r.invoice_date < '2011-01-01')"),
    ("strftime('%Y-%m-%d', invoice_date) >= '2010-12-31' AND strftime('%Y-%m-%d', r.invoice_date) < '2011-01-01'",
     "invoice_date >= '2010-12-31' AND r.invoice_date < '2011-01-01'"),
])
def test_retail_rewrite_preserves_date_boundaries(predicate, expected):
    with sqlite3.connect(":memory:") as db:
        db.executescript(SCHEMA["SCHEMA"] + SCHEMA["VIEW"])
        db.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,
               quantity,invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,?,'sku',1,?,1000000,'A','Germany')""",
            [(row, str(row), value) for row, value in enumerate([
                "2010-11-30 23:59:59", "2010-12-31 00:00:00", "2010-12-31 23:59:59", "2011-01-01 00:00:00",
            ], 1)],
        )
        prefix = "SELECT r.invoice FROM retail_transactions AS r WHERE "
        suffix = " AND country = 'Germany' ORDER BY invoice;"
        original = prefix + predicate + suffix
        rewritten = use_retail_date_index(original)
        assert rewritten == prefix + expected + suffix
        assert db.execute(original).fetchall() == db.execute(rewritten).fetchall() == [("2",), ("3",)]


@pytest.mark.parametrize("statement", [
    "SELECT * FROM retail_transactions WHERE invoice_date >= '2010-12-01' AND invoice_date < '2011-01-01'",
    "SELECT strftime('%Y-%m', invoice_date) FROM retail_transactions WHERE country = 'GB'",
    "SELECT count(*) FROM retail_transactions WHERE country = 'a AND strftime(''%Y-%m'', invoice_date) = ''2010-12'''",
    "SELECT * FROM retail_transactions WHERE strftime('%Y-%m', invoice_date) = '2010-12' -- comment",
    "SELECT * FROM retail_transactions WHERE strftime('%Y-%m', invoice_date) = '2010-12' OR country = 'GB'",
    "SELECT * FROM retail_transactions WHERE strftime('%Y-%m', invoice_date) = '2010-13'",
    "SELECT * FROM retail_transactions WHERE strftime('%Y-%m-%d', invoice_date) < '2011-01-01'",
    "SELECT * FROM retail_transactions WHERE strftime('%Y-%m-%d', invoice_date, 'localtime') >= '2010-12-01'",
    "SELECT * FROM retail_transactions JOIN other USING (invoice) WHERE strftime('%Y-%m', invoice_date) = '2010-12'",
    "SELECT * FROM retail_lines WHERE strftime('%Y-%m', invoice_date) = '2010-12'",
])
def test_retail_rewrite_leaves_other_queries_intact(statement):
    assert use_retail_date_index(statement) == statement


_CUSTOMER_QUESTION = "德国 2011 年 1 月的有 ID 的去重客户数是多少？只返回这个值。"
_INVOICE_QUERY = "SELECT COUNT(DISTINCT invoice) FROM retail_transactions WHERE country = 'Germany'"


@pytest.mark.parametrize(("question", "sql"), [
    ("德国 2011 年 1 月的销售发票数是多少？", _INVOICE_QUERY),
    ("德国 2011 年 1 月的有 ID 的去重客户数和发票数是多少？", _INVOICE_QUERY),
    (_CUSTOMER_QUESTION, _INVOICE_QUERY + " GROUP BY customer_id"),
    (_CUSTOMER_QUESTION, _INVOICE_QUERY + " AND customer_id IN (SELECT customer_id FROM retail_lines)"),
    (_CUSTOMER_QUESTION, _INVOICE_QUERY + "; SELECT 1"),
    (_CUSTOMER_QUESTION, _INVOICE_QUERY.replace("invoice", "customer_id")),
])
def test_retail_customer_binding_leaves_other_intents_and_shapes_unchanged(question, sql):
    assert bind_retail_customer_count(question, sql) == sql


async def test_retail_customer_binding_changes_the_value_and_journals_the_sql(settings):
    database = settings.databases.pop("demo_orders")
    settings.databases[RETAIL_DATABASE] = database
    settings.answer_style = "evidence_direct_v5"
    schema = SCHEMA["SCHEMA"] + SCHEMA["VIEW"]
    database.schema_path.write_text(schema, encoding="utf-8")
    with sqlite3.connect(database.path) as conn:
        conn.executescript(schema)
        conn.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,
               quantity,invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,?,'sku',1,'2011-01-15',1000000,?,?)""",
            [(1, "1", "A", "Germany"), (2, "1", "A", "Germany"),
             (3, "2", "A", "Germany"), (4, "3", None, "Germany"), (5, "4", "B", "France")],
        )
    proposed = _INVOICE_QUERY + " AND strftime('%Y-%m', invoice_date) = '2011-01'"
    executed = use_retail_date_index(proposed.replace("DISTINCT invoice", "DISTINCT customer_id"))
    app = create_app(
        settings,
        model_transport=httpx.MockTransport(lambda _: httpx.Response(200, json=completion(sql=proposed))),
    )
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test",
    ) as client:
        submit = await client.post("/tasks", json={
            "database_id": RETAIL_DATABASE, "question": _CUSTOMER_QUESTION,
        })
        task_id = submit.raise_for_status().json()["task_id"]
        task = await terminal(client, task_id)
        assert task["status"] == "COMPLETED", task["error"]
        assert task["report"]["sql"] == executed
        assert task["report"]["query_result"]["rows"] == [[1]]
        steps = (await client.get(f"/tasks/{task_id}/steps")).raise_for_status().json()["steps"]
        assert [step["input"]["sql"] for step in steps if step["kind"] == "sql"] == [executed]
        events = (await client.get(f"/tasks/{task_id}/events")).raise_for_status().json()["events"]
        assert [event["payload"] for event in events if event["type"] == "SQL_REWRITTEN"] == [
            {"rule": "retail_customer_count", "original_sql": proposed, "sql": executed},
        ]


async def test_retail_task_journals_the_executed_statement_in_a_v7_session(settings):
    database = settings.databases.pop("demo_orders")
    settings.databases[RETAIL_DATABASE] = database
    settings.answer_style = "evidence_direct_v5"
    settings.memory = MemorySettings(resources_identity="test-pinned")
    # Freeze the original policy receipt so an observation-only revision of these
    # files cannot accidentally make this legacy-session test use a new identity.
    v7_memory_policy = {
        "settings": settings.memory.model_dump(mode="json"),
        "source": {
            "__init__.py": "879020e14dc4d54856bae17231f450d07bc4de89308ff10ca23ab68822bec826",
            "models.py": "a9b7a30940e180626c53ba073ad160842a06d6d6fdb6b1194dc0129e947e9186",
            "policy.py": "ad529ee56ad07f81256a753c5ed464240273352469fd452febadfdd7f2b9e518",
            "resources.py": "7c1aa520fd3a2e4af4a33659445b0acb67c9fa7094ad12b25487c64b5426f837",
            "retrieval.py": "b6fe69bc2cc0d5d40b35ce6a08600f18f11852004d9b1591b5e8ba87108ceb08",
            "runtime.py": "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
            "state.py": "c3539336f5428f75d121ed516006b971ce1f9d3765c10fa7ea9a29085f6093ee",
            "state_rules.py": "732cf78f6fa7ec53d77942caf73236b3159aeec7fecea60e09efaa5c5d5374f3",
        },
        "sql_agent_sha256": "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
        "model_execution_sha256": "4a96f23fe93d7ded5aac8a671dbc2475c9cd63c94da1f272a1b5344a6c9a4a42",
    }
    v7_session_identity = hashlib.sha256(json.dumps(v7_memory_policy, sort_keys=True).encode()).hexdigest()
    schema = SCHEMA["SCHEMA"] + SCHEMA["VIEW"]
    database.schema_path.write_text(schema, encoding="utf-8")
    with sqlite3.connect(database.path) as conn:
        conn.executescript(schema)
        conn.execute(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,
               quantity,invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',1,'1','sku',1,'2010-12-31 23:59:59',1000000,'A','Germany')"""
        )
    prefix = "SELECT count(*) FROM retail_transactions WHERE "
    proposed = prefix + "strftime('%Y-%m', invoice_date) = '2010-12'"
    executed = prefix + "(invoice_date >= '2010-12-01' AND invoice_date < '2011-01-01')"
    app = create_app(
        settings,
        model_transport=httpx.MockTransport(lambda _: httpx.Response(200, json=completion(sql=proposed))),
        resource_transport=httpx.MockTransport(resources),
    )
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test",
    ) as client:
        sessions = MemoryRepository(app.state.tasks.repository)
        legacy_session = await sessions.create_session(RETAIL_DATABASE, v7_session_identity)
        created = await client.post("/tasks", json={
            "database_id": RETAIL_DATABASE, "question": "Count December lines",
            "session_id": legacy_session["session_id"],
        })
        task_id = created.raise_for_status().json()["task_id"]
        task = await terminal(client, task_id)
        assert task["status"] == "COMPLETED", task["error"]
        assert task["report"]["sql"] == executed
        assert task["report"]["query_result"]["rows"] == [[1]]
        steps = (await client.get(f"/tasks/{task_id}/steps")).raise_for_status().json()
        assert [step["input"]["sql"] for step in steps["steps"] if step["kind"] == "sql"] == [executed]


async def test_retail_month_followup_keeps_the_last_country(settings):
    database = settings.databases.pop("demo_orders")
    settings.databases[RETAIL_DATABASE] = database
    settings.answer_style = "evidence_direct_v5"
    settings.memory = MemorySettings(policy="state_on_demand", resources_identity="test-pinned")
    schema = SCHEMA["SCHEMA"] + SCHEMA["VIEW"]
    database.schema_path.write_text(schema, encoding="utf-8")
    with sqlite3.connect(database.path) as conn:
        conn.executescript(schema)
        conn.executemany(
            """INSERT INTO retail_lines(source_sheet,source_row,invoice,stock_code,
               quantity,invoice_date,unit_price_millionths,customer_id,country)
               VALUES('test',?,'1','sku',?, ?,1000000,'A',?)""",
            [(1, 2, "2011-10-05", "Belgium"), (2, 3, "2011-10-05", "Netherlands"),
             (3, 5, "2011-11-05", "Belgium"), (4, 7, "2011-11-05", "Netherlands")],
        )

    def sales(country, start, end):
        return (f"SELECT ROUND(SUM(sales_gbp), 6) AS sales_gbp FROM retail_transactions "
                f"WHERE country = '{country}' AND (invoice_date >= '{start}' AND invoice_date < '{end}')")

    belgium = sales("Belgium", "2011-10-01", "2011-11-01")
    netherlands = sales("Netherlands", "2011-10-01", "2011-11-01")
    stale = sales("Belgium", "2011-11-01", "2011-12-01")
    corrected = sales("Netherlands", "2011-11-01", "2011-12-01")
    replies = iter([belgium, netherlands, stale, stale])

    def model(request):
        messages = json.loads(request.content)["messages"]
        sql = next(replies)
        if sql == stale and messages[-1]["content"] == "再看2011 年 11 月呢？":
            assert any("Latest successful query: " + netherlands in msg["content"] for msg in messages)
        return httpx.Response(200, json=completion(sql=sql))

    app = create_app(settings, model_transport=httpx.MockTransport(model),
                     resource_transport=httpx.MockTransport(resources))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test",
    ) as client:
        session = await client.post("/sessions", json={"database_id": RETAIL_DATABASE})
        session_id = session.raise_for_status().json()["session_id"]
        turns = [
            ("比利时 2011 年 10 月的销售额是多少？", belgium, 2),
            ("那荷兰呢？", netherlands, 3),
            ("再看2011 年 11 月呢？", corrected, 7),
            ("再看比利时2011 年 11 月呢？", stale, 5),
        ]
        for question, statement, amount in turns:
            submitted = await client.post("/tasks", json={
                "database_id": RETAIL_DATABASE, "session_id": session_id, "question": question,
            })
            task_id = submitted.raise_for_status().json()["task_id"]
            task = await terminal(client, task_id)
            assert task["status"] == "COMPLETED", task["error"]
            assert task["report"]["sql"] == statement
            assert task["report"]["query_result"]["rows"] == [[amount]]
            if statement == corrected:
                events = (await client.get(f"/tasks/{task_id}/events")).raise_for_status().json()["events"]
                assert [event["payload"] for event in events if event["type"] == "SQL_REWRITTEN"] == [
                    {"rule": "retail_month_followup_country", "original_sql": stale, "sql": corrected},
                ]

