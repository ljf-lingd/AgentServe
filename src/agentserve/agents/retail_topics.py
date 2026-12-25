"""Resolve references to verified, single-country monthly retail topics."""

import re
from dataclasses import dataclass

from agentserve.agents.retail_followup import _month_bounds, _month_source


_COUNTRIES = {
    "英国": "United Kingdom", "德国": "Germany", "法国": "France", "荷兰": "Netherlands",
    "澳大利亚": "Australia", "西班牙": "Spain", "比利时": "Belgium", "瑞士": "Switzerland",
    "丹麦": "Denmark", "美国": "USA", "日本": "Japan", "巴西": "Brazil",
}
_METRICS = {"sales": "销售额", "cancel": "取消金额"}
_MONTH = re.compile(r"(?<!\d)([1-9]\d{3})\s*年\s*(0?[1-9]|1[0-2])\s*月")
_PAIR = re.compile(r"两(?:项|条|个|个数|个专题)|前(?:面)?两|两个数|其中[一1]项")
_LATEST = re.compile(r"最近(?:一次)?成功(?:查询|分析)|上次成功(?:查询|分析)|沿用最新版")
_POSITION = (
    re.compile(r"第[一1][项个条]|前[一1]个|前者|①"),
    re.compile(r"第[二2][项个条]|后[一1]个|后者|②"),
)
_REVISIT = re.compile(r"复算|重算|重查|重看|回到|改查|沿用|照旧|保留其余|按.{0,12}做")
_INDEPENDENT_TOPIC = re.compile(r"单列|单独(?:查|看|统计|核算)|另(?:开|查|算|列|做)|独立(?:查|看|统计|核算|再看)")
_NEW_SCOPE = re.compile(r"排名|前[五5]|所有国家|全部国家|发票(?:数|笔数)|客户数|数量|商品|按天|明细|去掉|清除|全量")
_CHANGE_COUNTRY = re.compile(rf"(?:国家|地区)(?:再)?(?:改成|改为|换成|换到)\s*({'|'.join(_COUNTRIES)})")
_ABANDON = re.compile(r"^(?:先)?(?:不查了|都不用了|不用查了|取消这次查询)[。！!]?$")
_UNRESOLVED = "无法唯一确定要恢复的专题。请明确国家、指标或选项序号。"


@dataclass(frozen=True)
class TopicReference:
    bounds: tuple[str, str] | None
    pair: bool
    latest: bool
    positions: tuple[int, ...]
    countries: frozenset[str]
    measures: frozenset[str]
    override_country: str | None


def topic_reference(question: str) -> TopicReference | None:
    if _NEW_SCOPE.search(question):
        return None
    dates = _MONTH.findall(question)
    bounds = _month_bounds(*map(int, dates[0])) if len(dates) == 1 and dates[0][0] != "9999" else None
    pair = bool(_PAIR.search(question))
    latest = bool(_LATEST.search(question))
    positions = tuple(i for i, pattern in enumerate(_POSITION) if pattern.search(question))
    correction = _CHANGE_COUNTRY.search(question)
    remaining = _CHANGE_COUNTRY.sub("", question)
    countries = frozenset(english for chinese, english in _COUNTRIES.items() if chinese in remaining)
    measures = frozenset(key for key, label in _METRICS.items() if label in question)
    if (bounds and len(countries) == len(measures) == 1 and not (pair or latest or correction)
            and _INDEPENDENT_TOPIC.search(question)):
        return None
    refers = pair or latest or bool(positions) or bool(_REVISIT.search(question) and (countries or measures))
    semantic_reply = bool(countries or measures) and not re.search(r"查|统计|核算|独立|另外", question)
    if bounds and not (refers or re.search(r"改成|改为|换成|换到", question)):
        return None
    if (len(dates) > 1 or not (refers or semantic_reply)
            or (not bounds and not (positions or semantic_reply or pair))):
        return None
    return TopicReference(bounds, pair, latest, positions, countries, measures,
                          _COUNTRIES[correction[1]] if correction else None)


def _source(row: dict) -> dict | None:
    if not row["verified"]:
        return None
    fact = _month_source(row["sql"], include_cancel=True)
    if fact is None:
        return None
    country, start, end, measure, _ = fact
    if measure not in _METRICS:
        return None
    return {"source_task_id": row["task_id"], "source_turn": row["turn_no"],
            "country": country, "bounds": (start, end), "metric": measure}


def _label(option: dict, *, show_origin: bool = False) -> str:
    name = next((cn for cn, en in _COUNTRIES.items() if en == option["country"]), option["country"])
    original = f"（原月份 {option['bounds'][0][:7]}）" if show_origin else ""
    return f"{name}的{_METRICS[option['metric']]}{original}"


def _prompt(bounds, options=()):
    if not options:
        return {"answer": _UNRESOLVED}
    a, b = options
    same = (a["country"], a["metric"]) == (b["country"], b["metric"])
    year, month = bounds[0][:7].split("-")
    return {"answer": f"要改查 {year} 年 {int(month)} 月，请选择一个专题。\n"
                      f"① {_label(a, show_origin=same)}\n② {_label(b, show_origin=same)}",
            "pending": {"options": options, "bounds": bounds}}


def _recovery(option, bounds, country):
    metric = option["metric"]
    column = "cancellation_gbp" if metric == "cancel" else "sales_gbp"
    start, end = bounds
    country = country or option["country"]
    sql = (f"SELECT ROUND(SUM({column}), 6) AS {column} FROM retail_transactions "
           f"WHERE country = '{country}' AND invoice_date >= '{start}' AND invoice_date < '{end}' "
           f"AND is_cancellation = {int(metric == 'cancel')}")
    return {"retail_recovery": option | {"bounds": bounds, "country": country, "sql": sql}}


def decide(question: str, reference: TopicReference | None, recent: list[dict], pending: dict | None):
    """Return a plan update, or leave the ordinary workbench path in charge."""
    if pending and _ABANDON.fullmatch(question.strip()):
        return {"retail_prompt": {"answer": "已结束本次选择。"}}
    if reference is None:
        return {}
    r = reference
    if not pending and r.bounds is None:
        return {"retail_prompt": _prompt(None)} if r.positions or r.pair else {}
    reuse_pending = pending and not r.pair and not r.latest
    bounds = r.bounds or (pending["bounds"] if reuse_pending else None)
    if bounds is None:
        return {}
    if reuse_pending:
        options = pending["options"]
    else:
        options = [s for row in recent if (s := _source(row)) is not None]
        if r.latest:
            return (_recovery(options[-1], bounds, r.override_country)
                    if recent and options and options[-1]["source_task_id"] == recent[-1]["task_id"]
                    else {"retail_prompt": _prompt(bounds)})
        if len(recent) != 2:
            return {"retail_prompt": _prompt(bounds)} if r.pair or r.positions else {}
        if len(options) != len(recent):
            return {"retail_prompt": _prompt(bounds)} if r.pair or r.positions else {}
    candidates = [
        option for i, option in enumerate(options)
        if (not r.positions or r.positions == (i,))
        and (not r.countries or frozenset({option["country"]}) == r.countries)
        and (not r.measures or frozenset({option["metric"]}) == r.measures)
    ]
    if len(candidates) == 1:
        return _recovery(candidates[0], bounds, r.override_country)
    if r.pair and not (r.positions or r.countries or r.measures) and len(candidates) == 2:
        first, second = candidates
        if all(first[k] == second[k] for k in ("country", "metric", "bounds")):
            return {"retail_prompt": _prompt(bounds)}
        return {"retail_prompt": _prompt(bounds, candidates)}
    if reuse_pending or r.pair or r.positions:
        return {"retail_prompt": _prompt(bounds)}
    return {}
