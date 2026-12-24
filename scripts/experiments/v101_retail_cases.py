"""Freeze a fresh UCI quality holdout after the first candidate was rejected."""

import argparse
import shutil
from pathlib import Path

from retail_history import write_json
from retail_replay import gold, rank, title
from run_v10_retail import read
from v10_retail_cases import BUYERS, FAMILIES, INVOICES, SALES, notice, scalar
from v6_phase_benchmark import file_sha


SLOTS = (
    ("法国", "丹麦", "2010-02", "2010-09"), ("德国", "澳大利亚", "2011-10", "2010-03"),
    ("瑞士", "英国", "2011-09", "2010-10"), ("比利时", "美国", "2010-11", "2011-05"),
    ("荷兰", "西班牙", "2011-03", "2010-08"), ("丹麦", "法国", "2011-04", "2011-11"),
    ("澳大利亚", "瑞士", "2010-04", "2011-06"), ("西班牙", "德国", "2010-12", "2011-02"),
)


def conversation(family, slot):
    left, right, initial, next_month = slot
    first = scalar(left, initial, SALES, f"麻烦核算{left}在{title(initial)}的销售额，给一个数值。")
    switch = scalar(right, initial, SALES, f"同月份和口径，地区调成{right}。", source=1,
                    country="SET", month="KEEP", metric="KEEP")
    month = title(next_month)
    if family == "keep_country":
        return [first, switch, scalar(right, next_month, SALES, f"最新的地区条件继续用，只换为{month}。",
                                      source=2, country="KEEP", month="SET", metric="KEEP")]
    if family == "explicit_country":
        return [first, switch, scalar(left, initial, SALES, f"这项销售额再回到{left}，保留当前月份。",
                                      source=2, country="SET", month="KEEP", metric="KEEP")]
    if family == "remove_country":
        return [first, switch, scalar(None, initial, SALES, "月度销售额仍按刚才的月份，合计所有国家的金额。",
                                      source=2, country="REMOVE", month="KEEP", metric="KEEP")]
    if family == "change_metric":
        return [first, scalar(left, initial, BUYERS, "按相同范围，统计有客户 ID 的去重客户数。",
                              source=1, country="KEEP", month="KEEP", metric="SET"),
                scalar(left, initial, INVOICES, "原有范围，改为销售发票数。",
                       source=2, country="KEEP", month="KEEP", metric="SET")]
    if family == "calendar_boundary":
        return [scalar(left, "2010-12", SALES, f"{left}在 2010 年 12 月的销售额给我一个值。"),
                scalar(left, "2011-01", SALES, "地区和销售额口径照旧，日期只看 2011 年 1 月。",
                       source=1, country="KEEP", month="SET", metric="KEEP"),
                notice("把日期设为 2014 年 4 月，其他条件不变。", "coverage")]
    if family == "source_after_gap":
        return [first, notice(f"另外请查{right} 2013 年 5 月的发票数量。", "coverage"),
                notice(f"还想知道{right} 2007 年 2 月的取消金额。", "coverage"),
                scalar(left, next_month, SALES, f"按上次成功查询的分析，期间改为 {month}。", source=1,
                       country="KEEP", month="SET", metric="KEEP")]
    if family == "ambiguous_topic":
        second = scalar(right, initial, "取消金额", f"再独立核算{right}在{title(initial)}的取消金额。")
        return [first, second, notice(f"把前面两项里说的那一项换到 {month}。", "clarify")]
    ranked = rank(next_month, SALES)
    ranked["question"] = (f"单独做一个排名：{month}按销售额取最高的五个国家。"
                          "显示国家原文和销售额，同额按国家原文升序。")
    return [first, switch, {**ranked, "kind": "query", "source": None,
                            "operations": {"country": "REBUILD", "month": "SET", "metric": "SET"},
                            "fields": {"country": None, "month": next_month, "metric": SALES}}]


def freeze(output, previous, database, schema):
    output.mkdir()
    old = read(previous / "workloads.json")
    if file_sha(database) != old["database_sha256"] or file_sha(schema) != old["schema_sha256"]:
        raise ValueError("Expected the same UCI data and schema for both formal cohorts")
    seen = {turn["question"] for name in ("development", "holdout")
            for s in read(previous / f"{name}.json") for turn in s["turns"]}
    sessions = []
    for index, family in enumerate(FAMILIES):
        for number in range(3):
            identifier = f"holdout2-{family}-{number + 1}"
            turns = conversation(family, SLOTS[(index + number) % len(SLOTS)])
            for turn_number, turn in enumerate(turns, 1):
                if turn["question"] in seen:
                    raise ValueError(f"Fresh holdout reuses an earlier question: {identifier}-{turn_number}")
                turn["id"] = f"{identifier}-{turn_number}"
                if turn["kind"] == "query":
                    turn.update(gold(database, [[turn]])[0][0])
            sessions.append({"id": identifier, "family": family, "turns": turns})
    for name in ("development.json", "warmup.json"):
        shutil.copyfile(previous / name, output / name)
    write_json(output / "holdout.json", sessions)
    if file_sha(database) != old["database_sha256"]:
        raise ValueError("Read-only reference computation altered the database")
    write_json(output / "workloads.json", {**old, "previous_workloads_sha256": file_sha(previous / "workloads.json"),
               "splits": {**old["splits"], "holdout": {"sessions": len(sessions),
                            "turns": sum(len(s["turns"]) for s in sessions),
                            "sha256": file_sha(output / "holdout.json")}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "previous", "database", "schema"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    freeze(args.output, args.previous, args.database, args.schema)
