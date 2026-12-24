"""Inspect V10 development fields and replay a narrow source lookup in shadow mode."""

import argparse
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

from retail_history import write_json


def fields(sql):
    """Describe common UCI aggregates and predicates from the captured SQL."""
    if not sql:
        return {}
    parts = re.split(r"\bFROM\b", sql, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return {}
    select, rest = parts
    if re.search(r"\b(SELECT|UNION|INTERSECT|EXCEPT|OR)\b", rest, re.I):
        return {}
    result = {}
    countries = re.findall(r"\bcountry\s*=\s*'([^']+)'", rest, re.I)
    where = re.split(r"\bWHERE\b", rest, maxsplit=1, flags=re.I)
    if len(countries) == 1:
        result["country"] = countries[0]
    elif len(where) == 1 or not re.search(r"\bcountry\b", re.split(r"\b(?:GROUP BY|ORDER BY)\b", where[1], flags=re.I)[0], re.I):
        result["country"] = None
    bounds = re.findall(r"\binvoice_date\s*(>=|<)\s*'([1-2][0-9]{3}-(?:0[1-9]|1[0-2])-01)'", rest, re.I)
    if len(bounds) == 2 and {operator for operator, _ in bounds} == {">=", "<"}:
        limits = dict(bounds)
        start = date.fromisoformat(limits[">="])
        end = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
        if limits["<"] == end.isoformat():
            result["month"] = limits[">="][:7]
    named = re.findall(r"\bSUM\s*\(\s*(?:\w+\.)?(sales_gbp|cancellation_gbp)\s*\)", select, re.I)
    entities = re.findall(r"\bCOUNT\s*\(\s*DISTINCT\s+(?:\w+\.)?(customer_id|invoice)\s*\)", select, re.I)
    if len(named) == 1 and not entities:
        result["metric"] = {"sales_gbp": "销售额", "cancellation_gbp": "取消金额"}[named[0].lower()]
    elif len(entities) == 1 and not named:
        if entities[0].lower() == "customer_id":
            result["metric"] = "有 ID 的去重客户数"
        else:
            invoice = re.search(r"\bis_cancellation\s*=\s*([01])\b", rest, re.I)
            if invoice:
                result["metric"] = "销售发票数" if invoice[1] == "0" else "取消发票数"
    return result


def source_shadow(question, selected, history):
    if selected or not re.search(r"(?:刚才|最近).{0,8}成功", question):
        return None
    if not re.search(r"[0-9]{4}\s*年\s*(?:0?[1-9]|1[0-2])\s*月", question):
        return None
    for row in reversed(history):
        if row["task"]["status"] != "COMPLETED" or not row["executed_sql"]:
            continue
        source = fields(row["executed_sql"])
        if source.get("country") and source.get("month") and source.get("metric") == "销售额":
            return row["task"]["turn_no"]
        break
    return None


def inspect(rows):
    histories = {}
    detail = []
    opportunities = Counter()
    for row in rows.values():
        target = row["target"]
        history = histories.setdefault(row["session"], [])
        proposed = source_shadow(target["question"], row["selected_turn"], history)
        history.append(row)
        candidate = fields(next((sql for sql in reversed(row["candidate_sql"]) if sql), None))
        executed = fields(row["executed_sql"])
        comparisons = {}
        for key, operation in target["operations"].items():
            expected = target["fields"][key]
            judgment = "unknown" if key not in executed else "correct" if executed[key] == expected else "wrong"
            comparisons[key] = {"operation": operation, "expected": expected, "judgment": judgment,
                                "candidate": candidate.get(key), "executed": executed.get(key)}
            opportunities[f"{operation}.{judgment}"] += 1
        detail.append({"id": target["id"], "kind": target["kind"], "correct": row["correct"],
                       "actual": row["actual"], "expected_source": row["expected_source"],
                       "selected_turn": row["selected_turn"], "source_visible": row["source_visible"],
                       "shadow_source": proposed, "fields": comparisons})
    proposals = [row for row in detail if row["shadow_source"] is not None]
    return {"opportunities": dict(opportunities), "clarifications_expected": sum(r["kind"] == "clarify" for r in detail),
            "clarifications_observed": sum(r["actual"] == "clarify" for r in detail),
            "shadow": {"proposals": len(proposals), "correct_source": sum(
                r["shadow_source"] == r["expected_source"] for r in proposals),
                "false_proposals": sum(r["shadow_source"] != r["expected_source"] for r in proposals),
                "baseline_passes_flagged": sum(r["correct"] for r in proposals),
                "rows": proposals}, "turns": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, inspect(json.loads(args.tasks.read_bytes())))


if __name__ == "__main__":
    main()
