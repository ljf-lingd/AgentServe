"""Check energy units, occupancy refusal and incomplete usage on hand examples."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/experiments"))

from v102_resource import energy_window, token_totals


def sample(t, *, pids=(11,), power=180):
    return {"monotonic": t, "energy_mj": 200_000_000 + t * 180_000,
            "instant_w": power, "pids": pids}


def test_energy_window_hand_calculation():
    samples = [sample(i) for i in range(121)]
    result = energy_window(samples, 0, 120, [11])
    assert result["valid"]
    assert result["counter_wh"] == pytest.approx(6)
    assert result["instant_integral_wh"] == pytest.approx(6)
    assert result["counter_wh"] / 3 == pytest.approx(2)
    assert energy_window(samples, .5, 119.5, [11])["counter_wh"] == pytest.approx(5.95)


def test_energy_refuses_foreign_process_gap_and_unproven_boundary():
    samples = [sample(i) for i in range(121)]
    shared = samples.copy()
    shared[7] = sample(7, pids=(11, 22))
    assert energy_window(shared, 0, 120, [11])["reason"] == "unproven_exclusivity"
    assert energy_window(samples[1:], 0, 120, [11])["reason"] == "missing_or_unordered_boundary"
    assert energy_window(samples[:10] + samples[12:], 0, 120, [11])["reason"] == "occupancy_sampling_gap"


def test_counter_reset_and_power_cross_check():
    valid = [sample(i, power=None) for i in range(121)]
    assert energy_window(valid, 0, 120, [11])["counter_wh"] == pytest.approx(6)
    valid[30]["energy_mj"] = 0
    assert not energy_window(valid, 0, 120, [11])["valid"]
    offset = [sample(i, power=150) for i in range(121)]
    assert not energy_window(offset, 0, 120, [11])["valid"]


def test_cost_unknown_does_not_become_zero_or_full_bill():
    usage = [{"prompt_tokens": 17, "completion_tokens": 3}, {"prompt_tokens": 9}, None]
    result = token_totals(usage, {"request": 3, "goal": 1, "session": 0})
    assert (result["usage_known"], result["usage_partial"], result["usage_unknown"]) == (1, 1, 1)
    assert (result["prompt_tokens"], result["completion_tokens"]) == (26, 3)
    assert result["tokens_per"] == dict.fromkeys(("request", "goal", "session"))
    zero = token_totals([], {"request": 0, "goal": 1})
    assert zero["tokens_per"] == {"request": None, "goal": 0}
