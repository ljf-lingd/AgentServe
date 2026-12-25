"""Calibrate and repeat V10.1 retail energy pairs with the V10.2 strategy disabled."""

import argparse
import asyncio
import importlib.util
import json
import re
import signal
import statistics
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from run_v101_retail import compare, fingerprint, measure
from run_v5_phase import interrupt
from v102_retail_cases import read, sha, write
from v102_resource import board_reader, energy_window


_QUEUE = re.compile(r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})?\s+(\S+)", re.M)


async def drain(client, endpoint):
    consecutive = 0
    async with asyncio.timeout(30):
        while consecutive < 2:
            metrics = (await client.get(endpoint)).raise_for_status().text
            observed = _QUEUE.findall(metrics)
            if {name for name, _ in observed} != {"running", "waiting"}:
                raise ValueError("Missing vLLM queue drain evidence")
            consecutive = consecutive + 1 if all(float(value) == 0 for _, value in observed) else 0
            if consecutive < 2:
                await asyncio.sleep(.2)
    return {"utc": time.time(), "monotonic": time.monotonic(), "metrics": observed}


@asynccontextmanager
async def measurement(endpoint, output, gpu_uuid, minimum_seconds):
    ready = read(output / "gpu-ready.json")
    allowed = {p["pid"] for p in ready["owned"]}
    queue = endpoint.removesuffix("/v1") + "/metrics"
    samples = []
    marks = {}
    stop = asyncio.Event()
    with board_reader(gpu_uuid) as (device, sample), (output / "power.jsonl").open(
        "x", encoding="utf-8"
    ) as stream:
        def take():
            observed = sample()
            stream.write(json.dumps(observed) + "\n")
            stream.flush()
            samples.append(observed)
            if set(observed["pids"]) - allowed:
                raise RuntimeError("GPU no longer exclusive to this engine")
            return observed

        async def collect():
            while not stop.is_set():
                take()
                try:
                    async with asyncio.timeout(1):
                        await stop.wait()
                except TimeoutError:
                    pass

        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client, asyncio.TaskGroup() as workers:
                marks["warmup_drained"] = await drain(client, queue)
                workers.create_task(collect())
                try:
                    await asyncio.sleep(60)
                    marks["start"] = take()
                    yield
                    marks["user_terminal"] = {"utc": time.time(), "monotonic": time.monotonic()}
                    marks["drained"] = await drain(client, queue)
                    marks["end"] = take()
                    await asyncio.sleep(60)
                finally:
                    stop.set()
        finally:
            write(output / "boundaries.json", {"device": device, "allowed_pids": sorted(allowed),
                                               "marks": marks})
    start, end = (marks[boundary]["monotonic"] for boundary in ("start", "end"))
    receipt = energy_window(samples, start, end, allowed)
    surrounding = [s["instant_w"] for s in samples if (s["monotonic"] < start or s["monotonic"] > end)
                   and s["instant_w"] is not None]
    gross = receipt.get("counter_wh")
    if gross is None:
        gross = receipt.get("instant_integral_wh")
    idle = statistics.mean(surrounding) if surrounding else None
    write(output / "energy.json", receipt | {
        "gross_wh": gross, "idle_mean_w": idle,
        "net_wh_sensitivity": gross - idle * (end - start) / 3600 if gross is not None and idle else None,
        "time_to_last_user_terminal_s": marks["user_terminal"]["monotonic"] - start,
        "meets_window": (receipt["valid"] and end - start >= minimum_seconds and receipt["samples"] >= 100),
    })


def repeated(sessions, count):
    return [{**s, "id": f"{repeat}:{s['id']}",
             "turns": [turn | {"id": f"{repeat}:{turn['id']}"} for turn in s["turns"]]}
            for repeat in range(1, count + 1) for s in sessions]


def equivalent(left, right):
    return all(
        left["quality"][key] == right["quality"][key]
        for key in ("turns", "correct", "complete_sessions", "http_usage")
    )


def summarize_pairs(pairs, aa_gap):
    comparisons = []
    arms = {"baseline": [], "candidate": []}
    threshold = max(.05, aa_gap)
    for pair in pairs:
        a, b = sorted(pair["windows"], key=lambda row: row["arm"])
        for window in (a, b):
            arms[window["arm"]].append(window)
            threshold = max(threshold, window["energy"]["method_gap_fraction"] or 0)
        if any(window["energy"]["gross_wh"] is None or not window["quality"]["complete_sessions"]
               for window in (a, b)):
            continue
        left = a["energy"]["gross_wh"] / a["quality"]["complete_sessions"]
        right = b["energy"]["gross_wh"] / b["quality"]["complete_sessions"]
        left_throughput = a["quality"]["complete_sessions"] / a["energy"]["time_to_last_user_terminal_s"]
        right_throughput = b["quality"]["complete_sessions"] / b["energy"]["time_to_last_user_terminal_s"]
        comparisons.append({"baseline_wh_per_session": left, "candidate_wh_per_session": right,
                            "relative_reduction": 1 - right / left if left else None,
                            "baseline_successful_sessions_per_second": left_throughput,
                            "candidate_successful_sessions_per_second": right_throughput,
                            "p95_change": b["quality"]["jct"]["p95"] / a["quality"]["jct"]["p95"] - 1})
    valid = len(comparisons) == 4 and len(pairs) == 4 and all(pair["valid"] for pair in pairs)
    totals = {}
    if valid:
        for arm, windows in arms.items():
            watt_hours = sum(w["energy"]["gross_wh"] for w in windows)
            complete = sum(w["quality"]["complete_sessions"] for w in windows)
            tokens = sum(w["quality"]["http_usage"]["prompt"] + w["quality"]["http_usage"]["completion"]
                         for w in windows)
            response_seconds = sum(w["energy"]["time_to_last_user_terminal_s"] for w in windows)
            totals[arm] = {"gpu_wh": watt_hours, "tokens": tokens, "complete_sessions": complete,
                           "workload_seconds": response_seconds,
                           "successful_sessions_per_second": complete / response_seconds,
                           "wh_per_session": watt_hours / complete, "tokens_per_session": tokens / complete}
    return {"pairs": comparisons, "noise_threshold": threshold, "arm_totals": totals,
            "evidence_of_reduced_wh_per_session": valid and all(
                row["relative_reduction"] is not None and row["relative_reduction"] > threshold
                for row in comparisons),
            "p95_guard_met": valid and all(row["p95_change"] <= .05 for row in comparisons)}


def same_instrument(previous, current, previous_runner):
    if previous == current:
        return True
    if previous_runner is None:
        return False
    runner = Path(__file__)
    recorded = previous["programs_sha256"][runner.name]
    if sha(previous_runner) != recorded:
        return False
    # A changed repetition schedule may reuse calibration if the actual measurement
    # and workload repetition code, together with all other fingerprints, match.
    boundary = "\ndef equivalent("
    if previous_runner.read_text(encoding="utf-8").partition(boundary)[0] != (
        runner.read_text(encoding="utf-8").partition(boundary)[0]
    ):
        return False
    return previous == (current | {"programs_sha256": current["programs_sha256"] | {runner.name: recorded}})


def required_formal_repeat(pilot, plan, directory):
    from math import ceil

    if pilot["valid"]:
        return plan["repeat"]
    attempted, = pilot["pairs"]
    windows = attempted["windows"]
    if len(windows) != 2 or any(
        not w["energy"]["valid"] or not w["energy"]["gross_wh"] or w["quality"]["http_usage"]["unknown"]
        for w in windows
    ):
        raise ValueError("Pilot must provide valid energy and usage evidence before extrapolating the window")
    if all(w["energy"]["meets_window"] for w in windows):
        raise ValueError("Pilot failed a condition other than insufficient window length")
    scores = {w["arm"]: {"rows": read(directory / w["output"] / "tasks.json"), "blocks": []}
              for w in windows}
    verdict = compare(scores)
    if verdict["regressed"] or verdict["source_mismatches"] or verdict["out_of_scope_recoveries"]:
        raise ValueError("Pilot has a quality regression")
    observed_seconds = min(w["energy"]["seconds"] for w in windows)
    observed_samples = min(w["energy"]["samples"] for w in windows)
    scale = max(plan["minimum_seconds"] / observed_seconds, plan["minimum_samples"] / observed_samples)
    return ceil(plan["repeat"] * scale)


def completed_formal_pairs(directory, plan):
    registered = read(directory / "registration.json")
    receipt = read(directory / "comparison.json")
    fields = ("stage", "repeat", "order", "aa_receipt_sha256", "pilot_receipt_sha256")
    if (any(registered[key] != plan[key] for key in fields) or
            not same_instrument(registered["identity"], plan["identity"], directory / "registered-runner.py")):
        raise ValueError("Continuation must match the original formal registration and instrument")
    pairs = receipt["pairs"]
    if not 0 < len(pairs) < len(plan["order"]) or not all(pair["valid"] for pair in pairs):
        raise ValueError("Continuation requires a proper prefix of valid completed pairs")
    for pair in pairs:
        for window in pair["windows"]:
            window.setdefault("source_run", directory.name)
    return pairs


def run(args):
    prior = read(args.frozen / "workloads.json")
    workload = args.frozen / "holdout.json"
    warmup = args.frozen / "warmup.json"
    identity = fingerprint(args, prior, workload)
    if (identity["database_sha256"] != prior["database_sha256"] or
            identity["schema_sha256"] != prior["schema_sha256"] or
            identity["cases_sha256"] != prior["splits"]["holdout"]["sha256"] or
            sha(warmup) != prior["warmup_sha256"]):
        raise ValueError("The fixed V10.1 measurement workload no longer matches its freezes")
    for file in (Path(__file__), Path(__file__).with_name("v102_resource.py")):
        identity["programs_sha256"][file.name] = sha(file)
    identity["minimum_window_seconds"] = args.minimum_seconds
    if args.stage != "aa":
        calibration = read(args.aa / "comparison.json")
        aa_identity = read(args.aa / "registration.json")["identity"]
        if not calibration["valid"] or not same_instrument(aa_identity, identity, args.previous_runner):
            raise ValueError("E1 requires a valid A/A with the same device, workloads and implementation")
    if args.stage == "formal":
        pilot = read(args.pilot / "comparison.json")
        pilot_plan = read(args.pilot / "registration.json")
        if not same_instrument(pilot_plan["identity"], identity, args.previous_runner):
            raise ValueError("E1 formal requires the same instrument and fixed business workload")
        required_repeat = required_formal_repeat(pilot, pilot_plan, args.pilot)
        if args.repeat != required_repeat:
            raise ValueError(f"Pilot requires {required_repeat} repeats per formal window")
    order = {
        "aa": [("baseline", "baseline")], "pilot": [("baseline", "candidate")],
        "formal": [("baseline", "candidate"), ("candidate", "baseline"),
                   ("candidate", "baseline"), ("baseline", "candidate")],
    }[args.stage]
    sessions = repeated(read(workload), args.repeat)
    warm = read(warmup)
    plan = {"stage": args.stage, "identity": identity, "repeat": args.repeat,
            "order": [list(arms) for arms in order], "normalize_metadata": True,
            "latency": "actual workbench task JCT",
            "minimum_seconds": args.minimum_seconds, "minimum_samples": 100, "maximum_method_gap": .05,
            "idle_before_after_seconds": 60, "v102_clarification": False,
            "source": "V10.1 frozen reuse for measurement; no new quality denominator"}
    if args.stage == "formal":
        plan.update(aa_receipt_sha256=sha(args.aa / "comparison.json"),
                    pilot_receipt_sha256=sha(args.pilot / "comparison.json"),
                    pilot_repeat=pilot_plan["repeat"])
    pairs = []
    if args.resume_from:
        pairs = completed_formal_pairs(args.resume_from, plan)
        plan["resume"] = {"run": args.resume_from.name, "completed_pairs": len(pairs),
                          "registration_sha256": sha(args.resume_from / "registration.json"),
                          "comparison_sha256": sha(args.resume_from / "comparison.json")}
    args.output.mkdir()
    write(args.output / "registration.json", plan)
    if pairs:
        write(args.output / "comparison.json", {"pairs": pairs, "valid": False})

    def observe(endpoint, directory):
        return measurement(endpoint, directory, args.gpu_uuid, args.minimum_seconds)

    for index, arms in enumerate(order[len(pairs):], len(pairs) + 1):
        pair = []
        outputs = {}
        for position, arm in enumerate(arms, 1):
            directory = args.output / f"pair-{index}-{position}-{arm}"
            print(f"stage={args.stage} pair={index} arm={arm} conversations={len(sessions)}", flush=True)
            cases, quality = measure(args, plan, directory, sessions, warm, arm, workload_window=observe)
            if sha(args.database) != identity["database_sha256"]:
                raise ValueError("Measurement query database changed")
            energy = read(directory / "energy.json")
            print(f"seconds={energy['seconds']:.1f} samples={energy['samples']} "
                  f"gross_wh={energy['gross_wh']} meets_window={energy['meets_window']}", flush=True)
            pair.append({"arm": arm, "quality": {k: quality[k] for k in
                         ("turns", "correct", "complete_sessions", "http_usage", "jct")},
                         "energy": energy, "output": directory.name})
            outputs[arm] = cases
        valid = all(w["energy"]["meets_window"] and w["energy"]["gross_wh"] > 0
                    and w["quality"]["http_usage"]["unknown"] == 0 for w in pair)
        if args.stage == "aa":
            first, second = (w["energy"]["gross_wh"] for w in pair)
            gap = abs(second - first) / first if first and second is not None else None
            valid = valid and equivalent(*pair) and gap is not None and gap <= .05
            pairs.append({"windows": pair, "valid": valid, "aa_gap": gap})
        else:
            a, b = sorted(pair, key=lambda w: w["arm"])
            verdict = compare({arm: {"rows": rows, "blocks": []} for arm, rows in outputs.items()})
            valid &= not (verdict["regressed"] or verdict["source_mismatches"] or
                          verdict["out_of_scope_recoveries"])
            valid &= b["quality"]["complete_sessions"] >= a["quality"]["complete_sessions"]
            pairs.append({"windows": pair, "valid": valid, "regressed": verdict["regressed"]})
        comparison = {
            "pairs": pairs, "valid": len(pairs) == len(order) and all(group["valid"] for group in pairs),
        }
        if args.stage == "formal":
            comparison["analysis"] = summarize_pairs(pairs, calibration["pairs"][0]["aa_gap"])
        write(args.output / "comparison.json", comparison)
        if not valid:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("aa", "pilot", "formal"))
    parser.add_argument("output", type=Path)
    for name in ("frozen", "database", "schema", "model-dir", "embedding-dir", "arctic-site", "nvml-file"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--vllm-python", required=True)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 4, 5), required=True)
    parser.add_argument("--minimum-seconds", type=int, choices=(100, 120), default=120)
    parser.add_argument("--aa", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--previous-runner", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Resume after the last fully measured valid pair")
    args = parser.parse_args()
    if (args.stage != "aa" and not args.aa) or (args.stage == "formal" and not args.pilot):
        parser.error("E1 requires A/A, and formal additionally requires the completed pilot")
    if args.resume_from and args.stage != "formal":
        parser.error("Only a formal measurement can continue a registered pair sequence")
    # Use the already installed driver binding without loading inference-environment dependencies.
    spec = importlib.util.spec_from_file_location("pynvml", args.nvml_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pynvml"] = module
    spec.loader.exec_module(module)
    signal.signal(signal.SIGTERM, interrupt)
    run(args)
