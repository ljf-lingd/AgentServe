"""Derive figures and metrics in a new directory; preserve historical results and labels."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from agentserve.analysis import efficiency, report


def _efficiency_case(case):
    """Read a completed G5 SQL case with the original frozen job list."""
    jobs = report.read(case / "workload.json")
    labels = {label["index"]: label for label in report.read(case / "evaluations.json")}
    snapshots = {row["index"]: row for row in map(report.read, (case / "tasks").glob("*.json"))}
    records = []
    for index, job in enumerate(jobs):
        row = snapshots.get(index, {"index": index, "status": "MISSING", "accepted": False})
        label = labels.get(index) if index in snapshots else None
        if row.get("job", job)["id"] != job["id"] or (
            label and (label["id"] != job["id"] or label["task_id"] != row.get("task_id"))
        ):
            raise ValueError(f"Job identity differs at index {index}")
        records.append({**row, "job": job, "evaluation": label})
    return efficiency.summarize(records, run_id=case.parent.name, arm=case.name, block="g5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--efficiency-case", help="export V9.0 evidence for a recorded G5 SQL case")
    args = parser.parse_args()
    root = args.run.resolve()
    if args.efficiency_case:
        if args.output is None:
            parser.error("--efficiency-case requires --output")
        case = root / args.efficiency_case
        if case.resolve().parent != root:
            parser.error("--efficiency-case must be a case directory inside the run")
        result = _efficiency_case(case)
        args.output.mkdir(parents=True, exist_ok=False)
        path = args.output / "efficiency-v1.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(path), "summary": result["summary"]}), flush=True)
        return

    from agentserve.analysis import plots

    output = args.output or root / ("derived-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    summary = report.read(root / "summary.json")
    result = report.derive(root, summary)
    result.update(
        source_summary_sha256=hashlib.sha256((root / "summary.json").read_bytes()).hexdigest(),
        analysis_source_sha256={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), Path(report.__file__), Path(plots.__file__)]
        },
    )
    (output / "analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plots.workload_plots(summary, root, output)
    plots.task_timeline(root, output, summary["performance_runs"])
    print(json.dumps({"output": str(output), "evidence": result["evidence"]}), flush=True)


if __name__ == "__main__":
    main()
