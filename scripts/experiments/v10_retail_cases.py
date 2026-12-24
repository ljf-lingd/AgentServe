"""V10 retail conversations and independent references over raw UCI lines."""

from retail_replay import COUNTRIES, METRICS, case, rank, title


SALES = "销售额"
BUYERS = "有 ID 的去重客户数"
INVOICES = "销售发票数"
FAMILIES = (
    "keep_country", "explicit_country", "remove_country", "change_metric",
    "calendar_boundary", "source_after_gap", "ambiguous_topic", "protected_shape",
)
SLOTS = {
    "development": (
        ("德国", "法国", "2010-04", "2011-02"),
        ("英国", "西班牙", "2011-03", "2010-11"),
        ("比利时", "荷兰", "2010-07", "2010-10"),
        ("法国", "英国", "2011-06", "2011-09"),
    ),
    "holdout": (
        ("瑞士", "丹麦", "2010-06", "2011-07"),
        ("澳大利亚", "比利时", "2010-08", "2011-04"),
        ("西班牙", "美国", "2011-01", "2011-10"),
        ("丹麦", "德国", "2010-09", "2011-08"),
        ("荷兰", "瑞士", "2011-11", "2010-06"),
        ("美国", "澳大利亚", "2011-02", "2010-12"),
    ),
}


def scalar(region, period, measure, question=None, *, source=None, **operations):
    if region is None:
        reference = case("英国", period, measure, question)
        reference["sql"] = reference["sql"].replace("AND country = ? ", "")
        reference["params"] = reference["params"][1:]
    else:
        reference = case(region, period, measure, question)
    return {**reference, "kind": "query", "source": source, "operations": operations,
            "fields": {"country": COUNTRIES[region] if region else None,
                       "month": period, "metric": measure}}


def notice(question, kind):
    return {"question": question, "kind": kind, "source": None, "operations": {}}


def conversation(family, slot, holdout):
    left, right, initial, next_month = slot
    first = scalar(left, initial, SALES)
    switch = scalar(right, initial, SALES, f"{right}的同一个月也查一下。" if holdout else f"改查{right}。",
                    source=1, country="SET", month="KEEP", metric="KEEP")
    month = title(next_month)
    if family == "keep_country":
        question = f"地区和统计口径照旧，月份用 {month}。" if holdout else f"月份改为 {month}，其余照旧。"
        return [first, switch, scalar(right, next_month, SALES, question, source=2,
                                      country="KEEP", month="SET", metric="KEEP")]
    if family == "explicit_country":
        question = (f"地区恢复为{left}，时间和统计口径沿用。" if holdout else f"还是切回{left}，同样是这个月。")
        return [first, switch, scalar(left, initial, SALES, question, source=2,
                                      country="SET", month="KEEP", metric="KEEP")]
    if family == "remove_country":
        question = (f"这个月所有国家合计是多少？用相同的统计口径。" if holdout else "去掉国家筛选，其他条件保持，给我一个合计。")
        return [first, switch, scalar(None, initial, SALES, question, source=2,
                                      country="REMOVE", month="KEEP", metric="KEEP")]
    if family == "change_metric":
        question = ("同一时期同一地区共有多少位不同的有客户 ID 的客户？" if holdout else
                    "保持国家和月份，改为统计有 ID 的去重客户数。")
        invoices = "按同一范围再给我不同的销售发票笔数。" if holdout else "同样条件，接着改查销售发票数。"
        return [first, scalar(left, initial, BUYERS, question, source=1,
                              country="KEEP", month="KEEP", metric="SET"),
                scalar(left, initial, INVOICES, invoices, source=2,
                       country="KEEP", month="KEEP", metric="SET")]
    if family == "calendar_boundary":
        start_month, end_month = ("2010-12", "2011-01") if holdout else ("2009-12", "2010-01")
        question = ("往后挪一个自然月，其余照旧。" if holdout else "只改到下一年的一月份，沿用刚才的地区和指标。")
        outside = ("沿用刚才的国家和销售额口径，查 2012 年 3 月。" if holdout else
                   "再把时间改到 2012 年 3 月，其他都保留。")
        return [scalar(left, start_month, SALES),
                scalar(left, end_month, SALES, question, source=1, country="KEEP", month="SET", metric="KEEP"),
                notice(outside, "coverage")]
    if family == "source_after_gap":
        question = (f"回到刚才成功出数的那笔分析，统计区间只换成 {month}。" if holdout else
                    f"沿用刚才成功查到的国家和指标，月份改到 {month}。")
        return [first, notice(f"插问 {right} 2012 年 2 月的取消金额。", "coverage"),
                notice(f"再问 {right} 2008 年 5 月的发票数。", "coverage"),
                scalar(left, next_month, SALES, question, source=1, country="KEEP", month="SET", metric="KEEP")]
    if family == "ambiguous_topic":
        question = (f"刚才两项里，把那一项改到 {month}。" if holdout else f"这两项分析中的一个改到 {month}。")
        return [first, scalar(right, initial, "取消金额"), notice(question, "clarify")]
    metric = "取消金额" if holdout else SALES
    result = rank(next_month, metric)
    result["question"] = (f"现在独立做国家排名，{month}各国{metric}最高的五个是哪些？"
                          f"只返回国家原文和{metric}，并列按国家原文升序。")
    return [first, switch, {**result, "kind": "query", "source": None,
                            "operations": {"country": "REBUILD", "month": "SET", "metric": "SET"},
                            "fields": {"country": None, "month": next_month, "metric": metric}}]


def workload(split):
    slots = SLOTS[split]
    samples = 2 if split == "development" else 3
    sessions = []
    for index, family in enumerate(FAMILIES):
        for number in range(samples):
            slot = slots[(index + number) % len(slots)]
            turns = conversation(family, slot, split == "holdout")
            sessions.append({"id": f"{split}-{family}-{number + 1}", "family": family,
                             "turns": turns})
    return sessions
