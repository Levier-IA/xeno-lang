"""Falsification tests for native Xeno-lang XL Persistent Mode."""

import ctypes
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from persistent_runner import (
    ARENA_SLOTS,
    HIST_N,
    N_STRAT,
    PersistentClock,
    Strategy,
    XenoPersistentEngine,
    compile_persistent_engine,
    parse_deadline,
)


def test_parse_deadline_units():
    assert parse_deadline("24h") == 86400.0
    assert parse_deadline("30m") == 1800.0
    assert parse_deadline("10s") == 10.0
    assert parse_deadline("250ms") == 0.25
    assert parse_deadline(5.5) == 5.5
    with pytest.raises(ValueError):
        parse_deadline("0s")
    with pytest.raises(ValueError):
        parse_deadline("forever")


def test_xl_compiled_kernels_exact_parity(tmp_path: Path):
    lib, so_path = compile_persistent_engine(out_dir=tmp_path)
    assert so_path.exists()

    # 1. clock_phase_i32
    assert lib.xl_persistent_clock_phase_i32(0.0, 0.0, 0, 5) == 4
    assert lib.xl_persistent_clock_phase_i32(100.0, 100.0, 0, 5) == 4
    assert lib.xl_persistent_clock_phase_i32(95.0, 100.0, 0, 5) == 3  # SAFE_LAND
    assert lib.xl_persistent_clock_phase_i32(80.0, 100.0, 0, 5) == 2  # VERIFY_HARDEN
    assert lib.xl_persistent_clock_phase_i32(10.0, 100.0, 0, 5) == 0  # EXPLORE
    assert lib.xl_persistent_clock_phase_i32(50.0, 100.0, 8, 5) == 0  # plateau -> EXPLORE
    assert lib.xl_persistent_clock_phase_i32(50.0, 100.0, 1, 5) == 1  # EXPLOIT

    # 2. ucb1_select_i32
    r_unv = (ctypes.c_double * N_STRAT)(1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v_unv = (ctypes.c_int32 * N_STRAT)(3, 0, 2, 0, 0, 0, 0, 0)
    assert lib.xl_persistent_ucb1_select_i32(r_unv, v_unv, 3, 5, 1.414) == 1

    rewards = [2.0, 9.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    visits = [10, 10, 10, 0, 0, 0, 0, 0]
    got_arm = lib.xl_persistent_ucb1_select_i32(
        (ctypes.c_double * N_STRAT)(*rewards),
        (ctypes.c_int32 * N_STRAT)(*visits),
        3,
        30,
        1.414,
    )
    assert got_arm == 1

    # 3. pareto_accept_i32 (strict monotone champion gate)
    assert lib.xl_persistent_pareto_accept_i32(99.0, 0.1, 1.0, 1.0, 1e-4, 0) == 0  # test fail
    assert lib.xl_persistent_pareto_accept_i32(1.5, 0.8, 1.0, 1.0, 1e-4, 1) == 1  # Pareto
    assert lib.xl_persistent_pareto_accept_i32(1.5, 1.2, 1.0, 1.0, 1e-4, 1) == 2  # score win
    assert lib.xl_persistent_pareto_accept_i32(1.0, 0.90, 1.0, 1.0, 1e-4, 1) == 3  # cheaper
    assert lib.xl_persistent_pareto_accept_i32(0.99, 0.5, 1.0, 1.0, 1e-4, 1) == 0  # regression

    # 4. stagnation_slope_f64
    hist = [1.0, 1.5, 2.0, 2.5, 3.0] + [0.0] * (HIST_N - 5)
    slope = lib.xl_persistent_stagnation_slope_f64((ctypes.c_double * HIST_N)(*hist), 5)
    assert abs(slope - 0.5) < 1e-12
    assert lib.xl_persistent_stagnation_slope_f64((ctypes.c_double * HIST_N)(*hist), 1) == 0.0

    # 5. xvm_arena_evict_i32 (pinned champion NEVER evicted even if oldest)
    ages = [99999.0, 10.0, 5.0] + [0.0] * (ARENA_SLOTS - 3)
    deltas = [0.001, 0.01, 0.5] + [0.0] * (ARENA_SLOTS - 3)
    pins = [1, 0, 0] + [1] * (ARENA_SLOTS - 3)
    victim = lib.xl_persistent_xvm_arena_evict_i32(
        (ctypes.c_float * ARENA_SLOTS)(*ages),
        (ctypes.c_float * ARENA_SLOTS)(*deltas),
        (ctypes.c_int32 * ARENA_SLOTS)(*pins),
        3,
        0.1,
    )
    assert victim == 1
    # All pinned -> -1
    all_pins = [1] * ARENA_SLOTS
    assert (
        lib.xl_persistent_xvm_arena_evict_i32(
            (ctypes.c_float * ARENA_SLOTS)(*ages),
            (ctypes.c_float * ARENA_SLOTS)(*deltas),
            (ctypes.c_int32 * ARENA_SLOTS)(*all_pins),
            3,
            0.1,
        )
        == -1
    )

    # 6. budget_pace_f64
    rem = lib.xl_persistent_budget_pace_f64(10.0, 100.0, 0.5)
    assert math.isclose(rem, 180.0, rel_tol=1e-12)
    assert lib.xl_persistent_budget_pace_f64(105.0, 100.0, 0.5) == 0.0


def test_end_to_end_deadline_run_and_safe_land(tmp_path: Path):
    calls = {"bad": 0, "good": 0, "weak": 0}

    def bad_arm(step, _phase, _champ):
        calls["bad"] += 1
        return 999.0, 0.1, {"arm": "bad", "step": step}, False  # always fails strict test

    def weak_arm(step, _phase, _champ):
        calls["weak"] += 1
        return 0.4, 2.0, {"arm": "weak", "step": step}, True

    def good_arm(step, _phase, _champ):
        calls["good"] += 1
        return 0.8 + min(0.1, step * 0.005), 0.9, {"arm": "good", "step": step}, True

    journal = tmp_path / "run.jsonl"
    eng = XenoPersistentEngine(
        deadline="0.35s",
        strategies=[
            Strategy("bad", bad_arm),
            Strategy("weak", weak_arm),
            Strategy("good", good_arm),
        ],
        arena_slots=4,
        journal_path=journal,
        build_dir=tmp_path,
    )
    res = eng.run(max_steps=40)
    assert res["backend"] == "xl-native"
    assert res["safe_landed"] is True
    assert res["champion_verified"] is True
    assert res["champion_payload"] if False else eng.champion_payload["arm"] == "good"
    assert res["champion_score"] >= 0.8
    assert res["evictions"] > 0
    assert res["arena_used"] <= 4
    # Champion slot must remain pinned and survive eviction.
    assert any(s.pinned and s.sha256 == res["champion_sha256"] for s in eng.arena)
    assert journal.exists()
    print(f"persistent_e2e: steps={res['total_steps']} champ={res['champion_score']:.3f} evictions={res['evictions']}")


def test_wal_resume_preserves_champion_and_elapsed_time(tmp_path: Path):
    journal = tmp_path / "resume.jsonl"
    strategies = [
        Strategy("a", lambda s, _p, _c: (0.5, 1.0, {"id": "a", "s": s}, True)),
        Strategy("b", lambda s, _p, _c: (0.9, 0.8, {"id": "b", "s": s}, True)),
    ]
    eng1 = XenoPersistentEngine(
        deadline="5s", strategies=strategies, journal_path=journal, build_dir=tmp_path
    )
    res1 = eng1.run(max_steps=6)
    assert res1["champion_score"] == 0.9
    assert eng1.verify_champion()

    eng2 = XenoPersistentEngine.resume_from_journal(
        journal, deadline="5s", strategies=strategies, build_dir=tmp_path
    )
    assert eng2.total_steps == 6
    assert eng2.champion_score == 0.9
    assert eng2.champion_sha256 == res1["champion_sha256"]
    assert eng2.verify_champion()
    res2 = eng2.run(max_steps=12)
    assert res2["total_steps"] == 12
    assert res2["champion_score"] == 0.9
    assert res2["elapsed_s"] >= res1["elapsed_s"]


def test_persistent_clock_tool():
    t = [100.0]
    ck = PersistentClock("10s", prior_elapsed_s=2.0, now_fn=lambda: t[0])
    s0 = ck.clock()
    assert math.isclose(s0["elapsed_s"], 2.0) and not s0["expired"]
    t[0] = 108.5
    s1 = ck.clock()
    assert math.isclose(s1["elapsed_s"], 10.5) and s1["expired"] and s1["remaining_s"] == 0.0
