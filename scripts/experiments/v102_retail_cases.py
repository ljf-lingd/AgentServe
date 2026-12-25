"""Freeze independent V10.2 dialogue, choice and retail_lines references."""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path

from retail_replay import case, rank, title

SALES, CANCEL = "销售额", "取消金额"
BUYERS, INVOICES = "有 ID 的去重客户数", "销售发票数"
DB_DIR = Path("data/databases/online_retail_ii")
FAMILIES = (
    "two_countries", "two_metrics", "two_topics", "two_months", "reversed_topics",
    "first", "second", "named_country", "named_metric", "latest",
    "rank", "all_countries", "counts", "coverage", "revision",
)
CLUSTERS = {"first": "position", "second": "position", "two_topics": "mixed",
            "reversed_topics": "mixed"}
PLACES = ("德国", "法国", "荷兰", "澳大利亚", "西班牙", "比利时", "瑞士", "丹麦")
MONTHS = {
    "development": ("2010-01", "2010-03", "2010-06", "2010-10", "2011-01"),
    "holdout": ("2009-12", "2010-07", "2010-08", "2011-03", "2011-05",
                "2011-07", "2011-08", "2011-09", "2011-10"),
}
LEADS = (
    "{country}在{month}的{metric}是多少？", "先核一下{month}{country}的{metric}。",
    "取{country}这个市场，查{month}的{metric}。", "月报先列{month}{country}的{metric}。",
    "第一笔分析做{country}，我要{month}的{metric}。", "{month}这期，先看{country}的{metric}。",
    "帮我核对{country}在{month}的{metric}。", "先给出{country}的{month}{metric}。",
)
ADDITIONS = (
    "再单独查{country}在{month}的{metric}。", "另一个项目，要{month}{country}的{metric}。",
    "另开一项，核算{country}的{month}{metric}。", "同一份表另外列{month}{country}的{metric}。",
    "独立再看{country}，指标是{month}的{metric}。", "{month}{country}的{metric}另算一项。",
    "另做个查询，给我{country}在{month}的{metric}。", "第二项单列{country}的{month}{metric}。",
)
AMBIGUOUS = (
    "前面两项里那项改查{month}。", "刚才那两项，帮我把其中一项重算到{month}。",
    "我们刚列的两个专题里，有一项要换到{month}。", "两条分析里的那条，期间用{month}。",
    "把其中一个专题的月份调到{month}，就是前面那两项里的。",
    "前述两项之一，月份设为{month}。", "那两个数里我想重查一个，改为{month}。",
    "前两项里提到的那个，改看{month}。",
)
SELECTED = (
    "前面两项取{pick}，换到{month}。", "刚才两个专题中，{pick}改查{month}。",
    "复算{pick}，统计月份改成{month}。", "按{pick}做，把期间放到{month}。",
    "{pick}保留其余条件，日期改为{month}。", "重看{pick}，月份用{month}。",
    "两个数里选{pick}，我需要{month}的结果。", "回到{pick}，月份设为{month}。",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def scope(country, month, metric):
    return {"country": country, "month": month, "metric": metric}


def query(fields, question, source=None, *, ranked=False):
    country, month, metric = (fields[key] for key in ("country", "month", "metric"))
    reference = rank(month, metric) if ranked else case(country or "英国", month, metric)
    if not ranked and country is None:
        reference["sql"] = reference["sql"].replace("AND country = ? ", "")
        reference["params"] = reference["params"][1:]
    return {**reference, "question": question, "action": "query", "fields": fields,
            "source": source, "shape": "rank" if ranked else "scalar",
            "unit": "GBP" if metric in {SALES, CANCEL} else "count",
            "null_policy": "no_matching_value"}


def wording(pattern, fields):
    return pattern.format(**(fields | {"month": title(fields["month"])}))


def clarify(question, options, selected, month, *, correction=None, choice="position"):
    fields = options[selected - 1] | {"month": correction or month}
    return {"question": question, "action": "clarify", "options": options, "month": month,
            "selected": selected, "choice": choice, "correction": correction,
            "followup": query(fields, None, selected)}


def goal(identifier, family, prefix, final, templates):
    return {"id": identifier, "family": family, "cluster": CLUSTERS.get(family, family),
            "prefix": prefix, "target": final, "structure": family, "wording": templates,
            "max_turns": len(prefix) + 1 + bool(final.get("followup"))}


def conversation(split, family, slot):
    index = FAMILIES.index(family)
    months = MONTHS[split]
    start, target, alternate = (months[(index + slot + n) % len(months)] for n in (0, 3, 1))
    a = PLACES[(slot + 3 * index) % len(PLACES)]
    b = PLACES[(slot + 3 * index + 1 + index % 6) % len(PLACES)]
    left_metric, right_metric = (CANCEL, SALES) if (slot + index) % 2 else (SALES, CANCEL)
    if family in {"two_countries", "named_country", "all_countries", "revision"}:
        right_metric = left_metric
    if family in {"two_metrics", "named_metric", "counts", "revision"}:
        b = a
    if family == "reversed_topics":
        a, b, left_metric, right_metric = b, a, right_metric, left_metric
    left = scope(a, start, left_metric)
    right = scope(b, alternate if family in {"two_months", "revision"} else start, right_metric)
    style, extra = (slot + index) % 8, (slot + index + 3) % 8
    first = query(left, wording(LEADS[style], left))
    second = query(right, wording(ADDITIONS[extra], right))
    selected = 1 + (slot + index) % 2
    if index < 5:
        final = clarify(AMBIGUOUS[style].format(month=title(target)), [left, right],
                        selected, target, choice="semantic" if slot % 3 == 2 else "position")
    elif index < 10:
        selected = {"first": 1, "second": 2, "latest": 2}.get(family, selected)
        topic = (left, right)[selected - 1]
        pick = {"first": "第一项", "second": "第二项", "named_country": topic["country"],
                "named_metric": topic["metric"], "latest": "最近一次成功查询"}[family]
        final = query(topic | {"month": target}, SELECTED[style].format(pick=pick, month=title(target)), selected)
    elif family == "rank":
        final = query(scope(None, target, SALES), rank(target, SALES)["question"], ranked=True)
    elif family == "all_countries":
        final = query(right | {"country": None}, f"同月同指标，取消{b}这个国家条件，合计全部国家。", 2)
    elif family == "counts":
        first = query(left | {"metric": SALES}, wording(LEADS[style], left | {"metric": SALES}))
        second = query(right | {"metric": BUYERS}, "按相同范围，统计有客户 ID 的去重客户数。", 1)
        final = query(right | {"metric": INVOICES}, "原有范围，改为销售发票数。", 2)
    elif family == "coverage":
        final = {"action": "coverage", "question": SELECTED[style].format(
            pick="第二项", month=title(f"{2014 + slot}-04"))}
    else:
        second = query(right, f"修订刚才的结果，仍是{b}{right_metric}，月份换成{title(alternate)}。", 1)
        final = query(right | {"month": target}, f"沿用最新版，{title(target)}再查同一项。", 2)
    return goal(f"{split}-{index + 1:02}-{slot + 1:02}", family, [first, second], final,
                [f"lead:{style}", f"additional:{extra}", f"{family}:{style}"])


def historical():
    rows = []
    for n, (a, b, month, next_month) in enumerate((
        ("澳大利亚", "瑞士", "2010-04", "2011-06"),
        ("西班牙", "德国", "2010-12", "2011-02"),
        ("法国", "丹麦", "2010-02", "2010-09"),
    ), 1):
        left, right = scope(a, month, SALES), scope(b, month, CANCEL)
        first = query(left, f"麻烦核算{a}在{title(month)}的销售额，给一个数值。")
        second = query(right, f"再独立核算{b}在{title(month)}的取消金额。")
        final = clarify(f"把前面两项里说的那一项换到 {title(next_month)}。",
                        [left, right], 2, next_month)
        rows.append(goal(f"history-q0-{n}", "q0", [first, second], final, ["archived-q0"])
                    | {"archive_goal": f"holdout2-ambiguous_topic-{n}-3"})
    return rows


def challenges():
    rows = []
    for n, family in enumerate(("window_gap", "choice_override", "abandon", "conflicting_choice",
                                "new_task_after_prompt", "same_topic_distinct_periods")):
        a, b = PLACES[n:n + 2]
        left = scope(a, "2010-11", SALES)
        right = scope(b, "2010-11", CANCEL)
        if family == "same_topic_distinct_periods":
            right = left | {"month": "2011-04"}
        prefix = [query(left, wording(LEADS[n], left)), query(right, wording(ADDITIONS[n], right))]
        if family == "window_gap":
            prefix += [{"action": "coverage", "question": f"另外请查{b}2014 年 4 月的发票数。"}]
        final = clarify("前面两项里那项改查2011 年 4 月。", [left, right], 1 + n % 2,
                        "2011-04", correction="2010-11" if n == 1 else None)
        if family == "abandon":
            final.update(choice="abandon", followup=None)
        elif family == "conflicting_choice":
            final.update(choice="literal", followup={
                "action": "unresolved", "question": f"第一项的{b}{CANCEL}。"})
        elif family == "new_task_after_prompt":
            final.update(choice="literal", followup=query(
                scope(None, "2010-11", SALES), rank("2010-11", SALES)["question"], ranked=True))
        rows.append(goal(f"challenge-{n + 1:02}", family, prefix, final, ["challenge"]))
    return rows


def turns(goal):
    yield from goal["prefix"]
    yield goal["target"]
    if goal["target"].get("followup"):
        yield goal["target"]["followup"]


def isolation(groups):
    def identities(goals):
        observed = [t for g in goals for t in turns(g)]
        return {
            "dialogues": {tuple(t["question"] for t in turns(g)) for g in goals},
            "goals": {g["id"] for g in goals},
            "questions": {re.sub(r"\s+", "", t["question"]) for t in observed if t["question"]},
            "structures": {g["structure"] for g in goals},
            "wording": {name for g in goals for name in g["wording"]},
            "sql_params": {(t["sql"], *t["params"]) for t in observed if t["action"] == "query"},
            "country_month": {(t["fields"]["country"], t["fields"]["month"])
                              for t in observed if t["action"] == "query"},
        }

    samples = {split: identities(goals) for split, goals in groups.items()}
    audit = {}
    for a, b in combinations(samples, 2):
        common = {key: len(samples[a][key] & samples[b][key]) for key in samples[a]}
        if common["dialogues"] or common["goals"]:
            raise ValueError(f"Duplicate goals across {a} and {b}")
        audit[f"{a}:{b}"] = common
    return audit


def freeze(output, database, schema):
    before = sha(database)
    groups = {
        "development": [conversation("development", family, 0) for family in FAMILIES],
        "holdout": [conversation("holdout", family, slot) for family in FAMILIES for slot in range(8)],
        "challenge": challenges(),
        "historical": historical(),
        "warmup": [goal("warmup", "warmup", [], query(scope("日本", "2011-11", SALES),
                                                    "请核算日本 2011 年 11 月的销售额。"), ["warmup"])],
    }
    audit = isolation(groups)
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for goals in groups.values():
            for g in goals:
                for turn in turns(g):
                    if turn["action"] == "query":
                        turn["expected"] = connection.execute(turn["sql"], turn["params"]).fetchall()
    if sha(database) != before:
        raise ValueError("Retail database changed during the read-only reference pass")
    output.mkdir()
    for split, goals in groups.items():
        write(output / f"{split}.json", goals)
    write(output / "manifest.json", {
        "protocol": "v102-retail-1", "authoring": "codex_assisted_synthetic",
        "database_sha256": before, "schema_sha256": sha(schema),
        "author_sha256": sha(Path(__file__)), "reference_sha256": sha(Path(__file__).with_name("retail_replay.py")),
        "partitions": {k: {"goals": len(v), "sha256": sha(output / f"{k}.json"),
                           "actions": dict(Counter(g["target"]["action"] for g in v))} for k, v in groups.items()},
        "cross_split_overlap": audit,
        "review_ids": [g["id"] for g in groups["holdout"] if g["id"].endswith(("-02", "-07"))],
        "holdout_blocks": [[g["id"] for g in groups["holdout"] if int(g["id"][-2:]) in slots]
                           for slots in ({1, 4, 6, 7}, {2, 3, 5, 8})],
    })


def load_split(path, split):
    registered = read(path / "manifest.json")["partitions"][split]
    artifact = path / f"{split}.json"
    if sha(artifact) != registered["sha256"]:
        raise ValueError(f"Frozen {split} changed")
    goals = read(artifact)
    if len(goals) != registered["goals"] or len({g["id"] for g in goals}) != len(goals):
        raise ValueError(f"Unexpected goal count or duplicate ID in {split}")
    return goals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--database", type=Path, default=DB_DIR / "online_retail_ii.sqlite")
    parser.add_argument("--schema", type=Path, default=DB_DIR / "schema.sql")
    args = parser.parse_args()
    freeze(args.output, args.database, args.schema)
