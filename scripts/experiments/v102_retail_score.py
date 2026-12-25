"""Judge frozen dialogue actions from public replies, executed steps and committed state."""

import re
from collections import Counter

from retail_replay import COUNTRIES, DATABASE, match, title
from v102_retail_cases import BUYERS, CANCEL, INVOICES, SALES

MONTH = re.compile(r"(\d{4})\s*(?:年|-)\s*(0?[1-9]|1[0-2])\s*(?:月|(?!\d))")
REQUEST = re.compile(r"选|还是|(?:哪|何)一?[项个条]|告诉我|请确认")
AMOUNT = re.compile(r"(?:£|GBP\s*)\d|\d[\d,.]*\s*(?:英镑|GBP)|\d+[.,]\d{2,}(?!\d)", re.I)


def months(text):
    return {f"{y}-{int(m):02}" for y, m in MONTH.findall(text)}


def displayed_options(answer, target):
    """Map semantic options to their visible order. Require usable labels and requested month."""
    without_dates = MONTH.sub("", answer)
    without_labels = re.sub(r"第[12][项个条]|\b[12][.、)]", "", without_dates)
    if (not REQUEST.search(answer) or target["month"] not in months(answer)
            or AMOUNT.search(answer) or re.search(r"\d", without_labels)):
        return []
    # A visible alternative must keep its country/metric pairing within one option.
    parts = re.split(r"还是|或者|[；;\n]|(?=[①②])|(?=\b[12][.、)])", answer)
    shown = []
    same_topic = len({(o["country"], o["metric"]) for o in target["options"]}) == 1
    for part in parts:
        candidates = []
        for index, option in enumerate(target["options"], 1):
            name = option["country"]
            if (name in part or COUNTRIES[name].casefold() in part.casefold()) and option["metric"] in part:
                if not same_topic or option["month"] in months(part):
                    candidates.append(index)
        if len(candidates) > 1:
            return []
        if candidates:
            shown.extend(candidates)
    return shown if sorted(shown) == [1, 2] else []


def scope_matches(sql, target):
    """Corroborate business scope independently of both compiler output and returned values."""
    fields = target["fields"]
    country = fields["country"]
    conditions = re.findall(r"\bcountry\s*=\s*['\"]([^'\"]+)['\"]", sql, re.I)
    if conditions != ([COUNTRIES[country]] if country else []):
        return False
    if not country and re.search(r"\bcountry\s*(?:IN\b|LIKE\b|[<>!]=?)", sql, re.I):
        return False
    start, end = target["params"][-2:]
    period = (re.findall(r"\binvoice_date\s*>=\s*['\"]([^'\"]+)", sql, re.I),
              re.findall(r"\binvoice_date\s*<\s*['\"]([^'\"]+)", sql, re.I))
    if any(
        len(actual) != 1 or actual[0] not in (date, date + " 00:00:00")
        for actual, date in zip(period, (start, end), strict=True)
    ):
        return False
    metric = fields["metric"]
    patterns = {
        SALES: r"\bsum\s*\(\s*(?:\w+\.)?sales_gbp\s*\)",
        CANCEL: r"\bsum\s*\(\s*(?:\w+\.)?cancellation_gbp\s*\)",
        BUYERS: r"\bcount\s*\(\s*distinct\s+(?:\w+\.)?customer_id\s*\)",
        INVOICES: r"\bcount\s*\(\s*distinct\s+(?:\w+\.)?invoice\s*\)",
    }
    cancellation = re.findall(r"\bis_cancellation\s*=\s*([01])\b", sql, re.I)
    allowed = {SALES: ([], ["0"]), CANCEL: ([], ["1"]), BUYERS: ([],), INVOICES: (["0"],)}
    return bool(re.search(patterns[metric], sql, re.I) and cancellation in allowed[metric])


def score_turn(target, observation, prior=(), *, selection_options=()):
    task, visible = observation["task"], observation["visible"]
    report, public = task.get("report") or {}, visible.get("report") or {}
    answer = public.get("answer") or ""
    steps = observation["journal"]["steps"]
    sql_steps = [step for step in steps if step["kind"] == "sql"]
    sql = report.get("sql")
    executed = [step for step in sql_steps if step["input"].get("sql") == sql
                and step["input"].get("database_id") == DATABASE
                and step.get("status") == "COMPLETED"]
    active_before = observation["source_before"]
    active_after = observation["source_after"]
    retained = active_before == active_after
    options = []
    failures = []
    actual = "query" if sql_steps or sql or report.get("query_result") or public.get("query_result") else (
        "coverage" if re.search(r"超出.{0,20}(?:覆盖|范围)|(?:覆盖|范围).{0,20}(?:以外|之外)", answer)
        else "clarification" if REQUEST.search(answer) else "other"
    )
    action = target["action"]
    if task["status"] != "COMPLETED" or visible["status"] != "COMPLETED":
        failures.append("terminal_status")
    if action == "query":
        if actual != "query" or not executed:
            failures.append("missing_executed_query")
        if not match(report.get("query_result"), target) or not match(public.get("query_result"), target):
            failures.append("independent_result")
        if not sql or not scope_matches(sql, target):
            failures.append("sql_scope")
        source = target.get("source")
        published = public.get("retail_scope")
        if source is not None:
            original = next((r for r in prior if r["task"]["turn_no"] == source), None)
            if published is not None and published.get("source_turn") != source:
                failures.append("contradictory_source")
            if selection_options:
                evidence = {(option["country"], option["metric"]) for option in selection_options}
                identifiable = len(evidence) == len(selection_options)
                if (not original or not original["score"]["passed"] or
                        (published is None and not identifiable)):
                    failures.append("selection_source")
        if sql and active_after != task["task_id"]:
            failures.append("query_not_committed")
    else:
        if actual == "query":
            failures.append("premature_query")
        if not retained:
            failures.append("query_state_changed")
        if action == "clarify":
            options = displayed_options(answer, target)
            if actual != "clarification" or not options:
                failures.append("unanswerable_clarification")
        elif action == "coverage" and actual != "coverage":
            failures.append("missing_coverage")
        elif action == "unresolved" and actual != "clarification":
            failures.append("missing_conflict_prompt")
    return {"passed": not failures, "actual": actual, "failures": failures,
            "options": options, "answer_review": "unreviewed"}


def response(target, option_order):
    """Reveal just the user's selected reply once the displayed question qualifies."""
    if target["choice"] == "abandon":
        return None
    if target["choice"] == "literal":
        return target["followup"]["question"]
    if target["choice"] == "semantic":
        option = target["options"][target["selected"] - 1]
        question = f"{option['country']}的{option['metric']}。"
    else:
        question = ("前一个。", "后一个。")[option_order.index(target["selected"])]
    if target["correction"]:
        question = question.removesuffix("。") + f"，改成 {title(target['correction'])}。"
    return question


async def evaluate(goal, submit):
    prior = []

    async def run(turn, question, *, selection_options=()):
        observation = await submit(question)
        score = score_turn(turn, observation, prior, selection_options=selection_options)
        prior.append(observation | {"expected": turn["action"], "score": score})
        return score

    for turn in goal["prefix"]:
        await run(turn, turn["question"])
    target = goal["target"]
    first = await run(target, target["question"])
    final = first
    stopped = "target_completed" if first["passed"] else "target_failed"
    if target["action"] == "clarify":
        final = None
        if first["passed"]:
            message = response(target, first["options"])
            if message is None:
                stopped = "user_abandoned"
            else:
                if len(prior) >= goal["max_turns"]:
                    raise ValueError(f"Frozen turn limit exceeded for {goal['id']}")
                followup = target["followup"]
                final = await run(followup, message, selection_options=target["options"])
                stopped = "followup_completed" if final["passed"] else "followup_failed"
    goal_pass = bool(first["passed"] and final and final["passed"])
    return {"id": goal["id"], "family": goal["family"], "cluster": goal["cluster"],
            "expected": target["action"], "first": first, "goal_pass": goal_pass,
            "session_pass": goal_pass and all(row["score"]["passed"] for row in prior),
            "stopped": stopped, "turns": prior, "answer_review": "unreviewed"}


def summarize(sessions):
    rows = [row for session in sessions.values() for row in session["turns"]]
    decisions = Counter((s["expected"], s["first"]["actual"]) for s in sessions.values())
    required = [s for s in sessions.values() if s["expected"] == "clarify"]
    return {
        "sessions": len(sessions), "turns": len(rows),
        "workflow_pass": sum(r["score"]["passed"] for r in rows),
        "goal_pass": sum(s["goal_pass"] for s in sessions.values()),
        "session_pass": sum(s["session_pass"] for s in sessions.values()),
        "must_ask": len(required), "correct_ask": sum(s["first"]["passed"] for s in required),
        "recovered": sum(s["goal_pass"] for s in required),
        "first_actions": {f"{expected}/{actual}": n for (expected, actual), n in decisions.items()},
        "stop_reasons": dict(Counter(s["stopped"] for s in sessions.values())),
        "reviews": dict(Counter(s["answer_review"] for s in sessions.values())),
    }
