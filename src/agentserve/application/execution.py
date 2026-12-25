"""Effective execution identity persisted with tasks; no new state or migration."""

import hashlib
import json
from pathlib import Path

from agentserve.agents import sql_prompt
from agentserve.agents.answer_policy import (
    BOUNDED_TEMPLATE,
    CONCISE_STYLES,
    DIRECT_EVIDENCE_STYLE,
    EVIDENCE_STYLES,
)
from agentserve.agents.retail_sql import RETAIL_DATABASE
from agentserve.config import Settings
from agentserve.llm.client import SQL_TOOLS
from agentserve.tools.sqlite import FUNCTION_PROFILES

# These revisions leave the session planning protocol unchanged.
# Pending tasks still compare the actual SQL agent fingerprint before resuming.
_SESSION_COMPATIBLE_SQL_AGENT = {
    "9a34b466b71c655e1d74f4dafe3785e4c5b62795215e8bafbb20a149323f04d6":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "68e66a0e950ac7f874948874f9158f359e7766f9f1a1f3b12d1bf523d7411330":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "9cc8f8928572c4405385f4d24e78d21ed7fec54dae90a29144290d2455c8472d":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "4eca958fc611d401e04cb92a84fb8d8662454ebc0923f6fba65337cd71488e19":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "ce0dd02454fa24a2bfb8f68b53544b65b6aaf49d5d6fb2c1161b69a6c89d6d9b":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "cebb1533a7bd0f0f3e2c6c1e7c3dae898ddc019c234dfe97968c4e44c366d501":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "355039e652f30fd7ef3362065a55969c4882ef903a69cf33142737e109f530b7":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
    "f382ab0f58f06a1472837c831987a50fe86717c5dd8fb80a87b9212dbb5d4772":
        "31dc7f292c934a2ebb3ceeb8f7fee8a0a4d8dd02c8c12da114c7f8d6a1d4f0af",
}

# V9 observations and candidate views preserve the durable state and snapshot
# formats. Pending tasks still compare the exact implementation and option.
_SESSION_COMPATIBLE_MEMORY_SOURCE = {
    "73242e74dee04723b2d957393605f5441ed1f7572b4279238c87a513de592666":
        "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
    "4a27678b5e1d22fe4b1c1e9f68e0240638a00758d52e7e6287ee78610e7abd82":
        "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
    "82f781d582844052f37ad98a3c0035fda1f017865b2835d80714fdb02f32e14b":
        "c3539336f5428f75d121ed516006b971ce1f9d3765c10fa7ea9a29085f6093ee",
    "c5655895ac47dec6d48af4a989605321a6334030a8a02e123fe4fb905d902980":
        "ad529ee56ad07f81256a753c5ed464240273352469fd452febadfdd7f2b9e518",
    "b64f2816a4418315b45246cdd054e528e8f9291f9b3ccaef9d4a037dbbcfe4af":
        "7c1aa520fd3a2e4af4a33659445b0acb67c9fa7094ad12b25487c64b5426f837",
    "5f1160b18459a9cd11d9a76568e6d19d9f21cc732e35978626849e10483e16ea":
        "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
    "42f0a6d8235f212e221ff1d8b8d941b3242d66edac9ef4b88591366bfca616c2":
        "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
    "5dd0b4e83ce81b0c126f7488fb4d8a647007cd9b289750b8984a5f971e1b1976":
        "1b3b652de6e076095dd6c008179acfa705e13db7cb7afdfa882b1cbdfe2fa95d",
    "47fae77667e255cb434e7312309df895c0b7cf4dae231c93f1b4722285d3576a":
        "c3539336f5428f75d121ed516006b971ce1f9d3765c10fa7ea9a29085f6093ee",
    "db0e751e9acb45133ead870679a9c4b3e6929926ab7c81bebd51943f0ef2e4a4":
        "732cf78f6fa7ec53d77942caf73236b3159aeec7fecea60e09efaa5c5d5374f3",
}


def execution_snapshot(settings: Settings) -> dict:
    prompt = json.dumps(
        [
            sql_prompt.initial_messages(
                "",
                schema="",
                context="",
                version=settings.sql_prompt_version,
                functions=sorted(FUNCTION_PROFILES[settings.sql_function_profile]),
            ),
            sql_prompt.FORMAT_REPAIR_PROMPT,
            sql_prompt.CONCISE_ANSWER_PROMPT
            if settings.answer_style in CONCISE_STYLES or settings.session_sam
            else None,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    contract = json.dumps(SQL_TOOLS, sort_keys=True, separators=(",", ":"))
    snapshot = {
        **settings.model_dump(mode="json"),
        "execution_identity": {
            "workflow_version": "sql-agent-v1",
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "tool_contract_sha256": hashlib.sha256(contract.encode()).hexdigest(),
            "sql_policy_version": "sqlite-readonly-v1",
            "allowed_functions": sorted(FUNCTION_PROFILES[settings.sql_function_profile]),
            "answer_policy_sha256": hashlib.sha256(BOUNDED_TEMPLATE.encode()).hexdigest()
            if settings.answer_style == "bounded_v1"
            else None,
            "schema_sha256": {
                key: hashlib.sha256(db.schema_path.read_bytes()).hexdigest()
                for key, db in settings.databases.items()
            },
        },
    }
    coverage = {
        key: [db.workbench.first_date.isoformat(), db.workbench.last_date.isoformat()]
        for key, db in settings.databases.items() if db.workbench
    }
    if coverage:
        snapshot["execution_identity"]["dataset_coverage"] = coverage
    if RETAIL_DATABASE in settings.databases:
        retail_policy = Path(__file__).resolve().parents[1] / "agents/retail_sql.py"
        snapshot["execution_identity"]["retail_date_policy_sha256"] = hashlib.sha256(
            retail_policy.read_bytes()
        ).hexdigest()
    if settings.knowledge is None:
        snapshot.pop("knowledge")
    if settings.metric is None:
        snapshot.pop("metric")
    if not settings.analysis_enabled:
        snapshot.pop("analysis_enabled")
    if not settings.session_sam:
        snapshot.pop("session_sam")
    if settings.session_sam_all_phases:
        root = Path(__file__).resolve().parents[1]
        snapshot["execution_identity"]["phase_sam_sha256"] = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("llm/client.py", "storage/steps.py", "application/service.py")
        }
    else:
        snapshot.pop("session_sam_all_phases")
    if settings.memory:
        snapshot["execution_identity"]["workflow_version"] = "sql-agent-memory-v2-repair-v1"
        memory_root = Path(__file__).resolve().parents[1] / "memory"
        sources = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(memory_root.glob("*.py"))
        }
        policy_sources = {
            name: _SESSION_COMPATIBLE_MEMORY_SOURCE.get(value, value)
            for name, value in sources.items()
        }
        if policy_sources != sources:
            snapshot["execution_identity"]["memory_implementation_sha256"] = sources
        material = {
            "settings": settings.memory.model_dump(mode="json", exclude={"optimization"}),
            "source": policy_sources,
        }
        sql_agent_sha256 = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "agents/sql.py").read_bytes()
        ).hexdigest()
        material["sql_agent_sha256"] = _SESSION_COMPATIBLE_SQL_AGENT.get(
            sql_agent_sha256, sql_agent_sha256
        )
        if material["sql_agent_sha256"] != sql_agent_sha256:
            snapshot["execution_identity"]["sql_agent_sha256"] = sql_agent_sha256
        material["model_execution_sha256"] = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "llm/execution.py").read_bytes()
        ).hexdigest()
        snapshot["execution_identity"]["memory_policy_sha256"] = hashlib.sha256(
            json.dumps(material, sort_keys=True).encode()
        ).hexdigest()
    else:
        snapshot.pop("memory", None)  # Preserve the V1 execution snapshot contract.
    if settings.answer_style in EVIDENCE_STYLES:
        snapshot["execution_identity"]["workflow_version"] = "sql-agent-v21-state-1"
        snapshot["execution_identity"]["answer_policy_sha256"] = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "agents/answer_policy.py").read_bytes()
        ).hexdigest()
    if settings.sql_prompt_version in {"evidence_v21", "evidence_v22"}:
        snapshot["execution_identity"]["sql_intent_policy_sha256"] = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "agents/sql_policy.py").read_bytes()
        ).hexdigest()
    if settings.sql_prompt_version == "evidence_v22":
        snapshot["execution_identity"]["workflow_version"] = (
            "sql-agent-v221-order-sql-1"
            if settings.answer_style == "evidence_v221"
            else "sql-agent-v22-order-sql-1"
        )
        snapshot["execution_identity"]["order_compiler_sha256"] = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "agents/order_sql.py").read_bytes()
        ).hexdigest()
    if settings.answer_style == DIRECT_EVIDENCE_STYLE:
        snapshot["execution_identity"]["workflow_version"] = "sql-agent-v5-direct-evidence-1"
    return snapshot
