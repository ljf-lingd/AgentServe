"""Offline Token denominators and board-energy windows for V10.2 experiments."""

import argparse
import json
import math
import time
from bisect import bisect_left
from contextlib import contextmanager
from pathlib import Path

def token_totals(usages, denominators):
    fields = ("prompt_tokens", "completion_tokens")
    usage = [entry or {} for entry in usages]
    prompt, completion = (sum(entry.get(key) or 0 for entry in usage) for key in fields)
    known_fields = [sum(entry.get(key) is not None for key in fields) for entry in usage]
    complete = known_fields.count(2)
    return {"requests": len(usage), "usage_known": complete, "usage_partial": known_fields.count(1),
            "usage_unknown": known_fields.count(0), "prompt_tokens": prompt,
            "completion_tokens": completion, "all_usage_known": complete == len(usage),
            "tokens_per": {name: (prompt + completion) / count if count and complete == len(usage) else None
                           for name, count in denominators.items()}}


def calibrate(v9, v101):
    old = {}
    for arm, data in v9["formal"]["arms"].items():
        aggregate = data["all"]
        phases = aggregate["phase"].values()
        prompt = sum(p["input_tokens"] for p in phases)
        completion = sum(p["output_tokens"] for p in phases)
        requests = sum(p["attempts"] for p in phases)
        passed = aggregate["passed"]
        old[arm] = {"prompt_tokens": prompt, "completion_tokens": completion, "requests": requests,
                    "workflow_pass": passed, "workflow_total": aggregate["n"],
                    "tokens_per_workflow": (prompt + completion) / passed,
                    "tokens_per_request": (prompt + completion) / requests}
    retail = {}
    for arm, data in v101["accepted"]["phases"]["holdout"]["metrics"].items():
        u = data["http_usage"]
        requests = u["known"] + u["unknown"]
        total = u["prompt"] + u["completion"]
        if u["unknown"]:
            raise ValueError("Historical calibration expects the fully linked V10.1 receipt")
        retail[arm] = {
            "prompt_tokens": u["prompt"], "completion_tokens": u["completion"],
            "requests": requests, "workflow_pass": data["passed"], "workflow_total": data["turns"],
            "session_pass": data["complete_sessions"], "session_total": data["sessions"],
            "tokens_per_request": total / requests, "tokens_per_workflow": total / data["passed"],
            "tokens_per_session": total / data["complete_sessions"],
            "tokens_per_goal": None,
        }
    return {"V9.2": old, "V10.1": retail, "actual_price": None, "actual_cash_savings": None}


def _interpolate(points, timestamp):
    times = [t for t, _ in points]
    index = bisect_left(times, timestamp)
    if index < len(points) and times[index] == timestamp:
        return points[index][1]
    a, left = points[index - 1]
    b, right = points[index]
    return left + (right - left) * (timestamp - a) / (b - a)


def energy_window(samples, start, end, allowed_pids, *, cadence=1.0):
    """Validate a drained exclusive window. Distinguish instant W from averaged W."""
    if end <= start:
        raise ValueError("Energy window requires ordered monotonic boundaries")
    times = [s["monotonic"] for s in samples]
    if (not samples or times[0] > start or times[-1] < end
            or any(a >= b for a, b in zip(times, times[1:]))):
        return {"valid": False, "reason": "missing_or_unordered_boundary"}
    before = max(i for i, t in enumerate(times) if t <= start)
    after = min(i for i, t in enumerate(times) if t >= end)
    window = samples[before:after + 1]
    if any(s.get("pids") is None or not set(s["pids"]) <= set(allowed_pids) for s in window):
        return {"valid": False, "reason": "unproven_exclusivity"}
    if any(b["monotonic"] - a["monotonic"] > 2 * cadence for a, b in zip(window, window[1:])):
        return {"valid": False, "reason": "occupancy_sampling_gap"}

    counter = [(s["monotonic"], s["energy_mj"]) for s in window if s.get("energy_mj") is not None]
    power = [(s["monotonic"], s["instant_w"]) for s in window if s.get("instant_w") is not None]
    counter_wh = integrated_wh = None
    if (len(counter) >= 2 and counter[0][0] <= start and counter[-1][0] >= end
            and all(b[1] >= a[1] for a, b in zip(counter, counter[1:]))):
        counter_wh = (_interpolate(counter, end) - _interpolate(counter, start)) / 3_600_000
    if (len(power) >= 2 and power[0][0] <= start and power[-1][0] >= end
            and all(math.isfinite(w) and w >= 0 for _, w in power)
            and all(b[0] - a[0] <= 2 * cadence for a, b in zip(power, power[1:]))):
        missing = sum(min(b[0], end) - max(a[0], start)
                      for a, b in zip(power, power[1:]) if b[0] - a[0] > 1.5 * cadence)
        if 1 - missing / (end - start) >= .99:
            bounded = [(start, _interpolate(power, start)),
                       *((t, w) for t, w in power if start < t < end),
                       (end, _interpolate(power, end))]
            integrated_wh = sum((u + v) * (b - a) / 2 for (a, u), (b, v) in
                                zip(bounded, bounded[1:])) / 3600
    disagreement = (abs(integrated_wh - counter_wh) / counter_wh
                    if counter_wh and integrated_wh is not None else None)
    valid = ((counter_wh is not None or integrated_wh is not None)
             and (disagreement is None or disagreement <= .05))
    return {"valid": valid, "seconds": end - start, "samples": len(window),
            "counter_wh": counter_wh, "instant_integral_wh": integrated_wh,
            "method_gap_fraction": disagreement,
            "reason": None if valid else "missing_measurement_or_cross_check_failed"}


@contextmanager
def board_reader(gpu_uuid):
    import pynvml as nv

    def available(operation, *args):
        try:
            return operation(*args)
        except nv.NVMLError_NotSupported:
            return None

    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByUUID(gpu_uuid)

        def sample():
            raw = nv.nvmlDeviceGetFieldValues(gpu, [nv.NVML_FI_DEV_POWER_INSTANT])[0]
            return {
                "monotonic": time.monotonic(), "utc": time.time(),
                "energy_mj": available(nv.nvmlDeviceGetTotalEnergyConsumption, gpu),
                "instant_w": raw.value.uiVal / 1000 if raw.nvmlReturn == nv.NVML_SUCCESS else None,
                "instant_status": raw.nvmlReturn,
                "power_usage_w": nv.nvmlDeviceGetPowerUsage(gpu) / 1000,
                "temperature_c": nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
                "pids": [process.pid for process in nv.nvmlDeviceGetComputeRunningProcesses(gpu)],
            }

        yield ({"gpu_uuid": gpu_uuid, "driver": nv.nvmlSystemGetDriverVersion(),
                "name": nv.nvmlDeviceGetName(gpu)}, sample)
    finally:
        nv.nvmlShutdown()


def probe(gpu_uuid, count):
    with board_reader(gpu_uuid) as (device, sample):
        samples = [sample()]
        for _ in range(count - 1):
            time.sleep(1)
            samples.append(sample())
    return device | {"samples": samples, "compute_occupied": any(s["pids"] for s in samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    historical = commands.add_parser("calibrate")
    historical.add_argument("v9", type=Path)
    historical.add_argument("v101", type=Path)
    historical.add_argument("output", type=Path)
    hardware = commands.add_parser("probe")
    hardware.add_argument("gpu_uuid")
    hardware.add_argument("--samples", type=int, default=5)
    hardware.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (calibrate(json.loads(args.v9.read_bytes()), json.loads(args.v101.read_bytes()))
              if args.command == "calibrate" else probe(args.gpu_uuid, args.samples))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
