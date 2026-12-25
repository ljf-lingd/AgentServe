"""Resolve an explicit return to a successful monthly retail sales analysis."""

import re
from datetime import date


_MONTH_CHANGE = (
    r"(?:再\s*)?(?:把\s*)?(?:时间|月份|统计(?:区间|月份|期间)|日期|期间)\s*"
    r"(?:只\s*)?(?:改到|改为|改成|换到|换成|用|设为|调到)\s*"
    r"(?P<year>[0-9]{4})\s*年\s*(?P<month>0?[1-9]|1[0-2])\s*月"
)
_SUCCESS = re.compile(
    r"\s*(?:沿用|回到|继续|按|接着做)\s*(?:刚才|上次|最近(?:一次)?)\s*"
    r"(?:成功(?:查到|查过|查询|执行|出数)|查成功|查出结果)(?:的)?\s*"
    r"(?:国家和指标|(?:那(?:笔|次|项|个|条))?(?:经营)?(?:分析|查询|统计))?"
    r"\s*[，,。]\s*" + _MONTH_CHANGE + r"\s*[。？?]?\s*"
)
_COVERAGE_CHANGE = re.compile(
    r"\s*" + _MONTH_CHANGE + r"\s*(?:[，,]\s*(?:其余照旧|其他都保留|其他条件不变))?\s*[。？?]?\s*"
)
_METRIC_CHANGE = re.compile(
    r"\s*(?:保持(?:国家|地区)和(?:月份|时间)|(?:按\s*)?(?:同一范围|相同范围|同样条件|原有范围))"
    r"\s*[，,]?\s*(?:接着|再)?\s*(?:改为|改查|改成|换算|统计|只统计|给我)\s*(?:统计\s*)?"
    r"(?:(?P<buyers>有\s*(?:客户\s*)?ID\s*的\s*(?:去重|不同)客户数)"
    r"|(?P<invoices>(?:不同的)?销售发票(?:数|笔数)))\s*[。？?]?\s*",
    re.IGNORECASE,
)
_MONTH_QUERY = re.compile(
    r"\s*SELECT\s+(?:"
    r"(?P<amount>ROUND\s*\(\s*SUM\s*\(\s*(?P<column>sales_gbp|cancellation_gbp)\s*\)\s*,\s*6\s*\))|"
    r"COUNT\s*\(\s*DISTINCT\s+(?P<count>customer_id|invoice)\s*\))"
    r"(?:\s+AS\s+[a-z_][a-z_0-9]*)?\s+FROM\s+retail_transactions\s+WHERE\s+(?P<where>[^;]+?)\s*;?\s*",
    re.IGNORECASE,
)
_COUNTRY = re.compile(r"country\s*=\s*'([a-z][a-z .-]*)'", re.IGNORECASE | re.ASCII)
_START = re.compile(r"invoice_date\s*>=\s*'([0-9]{4}-(?:0[1-9]|1[0-2])-01)'", re.IGNORECASE)
_END = re.compile(r"invoice_date\s*<\s*'([0-9]{4}-(?:0[1-9]|1[0-2])-01)'", re.IGNORECASE)
_SALE_LINES = re.compile(r"is_cancellation\s*=\s*0", re.IGNORECASE)
_CANCEL_LINES = re.compile(r"is_cancellation\s*=\s*1", re.IGNORECASE)
_KNOWN_CUSTOMER = re.compile(r"customer_id\s+IS\s+NOT\s+NULL", re.IGNORECASE)


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    return (date(year, month, 1).isoformat(),
            date(year + (month == 12), month % 12 + 1, 1).isoformat())


def month_change(question: str, *, explicit_source: bool = False) -> tuple[str, str] | None:
    pattern = _SUCCESS if explicit_source else _COVERAGE_CHANGE
    match = pattern.fullmatch(question)
    if match:
        try:
            return _month_bounds(int(match["year"]), int(match["month"]))
        except ValueError:
            return None
    return None


def metric_change(question: str) -> str | None:
    match = _METRIC_CHANGE.fullmatch(question)
    return match.lastgroup if match else None


def _month_source(source_sql: str, *, include_cancel=False) -> tuple[str, str, str, str, bool] | None:
    match = _MONTH_QUERY.fullmatch(source_sql)
    if match is None:
        return None
    raw_terms = re.split(r"\s+AND\s+(?=(?:[^']*'[^']*')*[^']*$)", match["where"], flags=re.I)
    terms = [term.strip().strip("() \t\r\n") for term in raw_terms]
    country = next((m[1] for term in terms if (m := _COUNTRY.fullmatch(term))), None)
    start = next((m[1] for term in terms if (m := _START.fullmatch(term))), None)
    end = next((m[1] for term in terms if (m := _END.fullmatch(term))), None)
    sales_only = any(_SALE_LINES.fullmatch(term) for term in terms)
    cancel_only = include_cancel and any(_CANCEL_LINES.fullmatch(term) for term in terms)
    known_customer = any(_KNOWN_CUSTOMER.fullmatch(term) for term in terms)
    measure = {"sales_gbp": "sales", "cancellation_gbp": "cancel"}.get(
        (match["column"] or "").lower(), (match["count"] or "").lower())
    if (country is None or start is None or end is None
            or len(terms) != 3 + sales_only + cancel_only + known_customer
            or (sales_only and measure == "customer_id") or (known_customer and measure != "customer_id")
            or (measure == "cancel" and (not include_cancel or sales_only))
            or (cancel_only and measure != "cancel")
            or (measure == "invoice" and not sales_only)):
        return None
    try:
        if (start, end) != _month_bounds(int(start[:4]), int(start[5:7])):
            return None
    except ValueError:
        return None
    return country, start, end, measure, sales_only


def monthly_sales(source_sql: str, bounds: tuple[str, str]) -> tuple[str, str] | None:
    source = _month_source(source_sql)
    if source is None or source[3] != "sales":
        return None
    country, _, _, _, sales_only = source
    start, end = bounds
    sql = ("SELECT ROUND(SUM(sales_gbp), 6) AS sales_gbp FROM retail_transactions "
           f"WHERE country = '{country}' AND invoice_date >= '{start}' AND invoice_date < '{end}'")
    if sales_only:
        sql += " AND is_cancellation = 0"
    return country, sql


def monthly_count(source_sql: str, measure: str) -> tuple[str, tuple[str, str], str] | None:
    source = _month_source(source_sql)
    if source is None:
        return None
    country, start, end, _, _ = source
    projection = ("COUNT(DISTINCT customer_id) AS buyer_count" if measure == "buyers" else
                  "COUNT(DISTINCT invoice) AS sales_invoice_count")
    sql = (f"SELECT {projection} FROM retail_transactions WHERE country = '{country}' "
           f"AND invoice_date >= '{start}' AND invoice_date < '{end}'")
    if measure == "invoices":
        sql += " AND is_cancellation = 0"
    return country, (start, end), sql
