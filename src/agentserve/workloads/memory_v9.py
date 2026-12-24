"""Independent order references for long histories and model SQL fallback."""

from copy import deepcopy


CITIES = ("Shanghai", "Beijing", "Shenzhen")
STATUSES = ("completed", "pending", "cancelled")


def _reference(fields, parity=None):
    predicates = [f"c.city = '{fields['city']}'"]
    if "status" in fields:
        predicates.append(f"o.status = '{fields['status']}'")
    if parity is not None:
        predicates.append(f"o.order_id % 2 = {parity}")
    return ("SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE "
            + " AND ".join(predicates))


def long_histories(pilot):
    """Freeze complete conversations. SQL references use explicit fixture fields."""
    conversations, gold = [], {}
    designs = ((30, 12), (31, 15), (32, 18)) if pilot else tuple(
        (i, (20, 28, 36)[i % 3]) for i in range(24)
    )
    for index, prefix in designs:
        case = f"{'p' if pilot else 'f'}-long-{index:02d}"
        name = f"订单经营复核{index:02d}"
        turns, versions = [], {}
        fields = {"city": CITIES[index % len(CITIES)], "metric": "订单笔数", "outputs": ["metric"]}
        removed = []

        def add(question, bucket, state, deleted, *, source=None, parity=None, explain=False):
            turn_no = len(turns) + 1
            case_id = f"{case}-{turn_no:02d}"
            turns.append({"id": case_id, "question": question, **({"answer_mode": "explain"} if explain else {})})
            gold[case_id] = {
                "sql": _reference(state, parity), "state": deepcopy(state), "removed": deleted.copy(),
                "operators": {key: "describe" if key in {"metric", "outputs"} else "eq" for key in state},
                "bucket": bucket, "ordered": True, "tags": [bucket], "clarify": False,
                "family": index % 12, "length": prefix + 2, "source_turn": source,
                "distance": turn_no - source if source else None,
            }
            versions[turn_no] = (deepcopy(state), deleted.copy())

        add(f'新建“{name}”，统计{fields["city"]}的订单笔数，只输出笔数。', "new", fields, removed)
        for turn_no in range(2, prefix + 1):
            if turn_no % 4 == 2:
                fields["city"] = CITIES[(index + turn_no // 4 + 1) % len(CITIES)]
                change = f'城市改为{fields["city"]}'
            elif turn_no % 4 in {0, 3}:
                fields["status"] = STATUSES[(index + turn_no + turn_no // 4) % len(STATUSES)]
                removed = []
                change = f'订单状态改为{fields["status"]}'
            else:
                fields.pop("status", None)
                removed = ["status"]
                change = "取消订单状态筛选"
            add(f'继续“{name}”，{change}，其余条件不变。', "correction", fields, removed,
                source=turn_no - 1)

        target = prefix if index % 2 == 0 else prefix - 2
        chosen, deleted = versions[target]
        add(f'恢复“{name}”的 turn:{target}，保持原有筛选和输出，重新查询。', "compiled_explain",
            chosen, deleted, source=target, explain=True)
        parity = index % 2
        qualifier = "奇数" if parity else "偶数"
        add(
            f'恢复“{name}”的最新版本，保留统计要求和当前筛选，只统计 order_id 为{qualifier}的订单，只输出笔数。',
            "long_model_explain" if index % 4 < 2 else "long_model_sql",
            chosen, deleted, source=prefix + 1, parity=parity, explain=index % 4 < 2,
        )
        conversations.append({"id": case, "database_id": "business_orders_v1", "family": index % 12,
                              "turns": turns})
    return conversations, gold
