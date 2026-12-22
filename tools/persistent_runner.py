"""Native Xeno-lang XL Persistent Mode runner & XVM bounded checkpoint arena.

Provides a home-made, deadline-driven optimization runtime modeled on
persistent-mode execution (wall-clock deadline, no fixed effort cap):

- Compiles ``tests/persistent_engine.xl`` via ``xlc.py`` into a temp cache
  directory outside the repository (zero stray build artifacts in git).
- Exposes ``PersistentClock`` (exact analog of an iterative ``clock`` tool:
  ``elapsed_s``, ``remaining_s``, ``progress``, ``expired``).
- Drives an ``EXPLORE -> EXPLOIT -> VERIFY_HARDEN -> SAFE_LAND -> STOP`` phase
  machine in native XL-compiled C99 with deterministic UCB1 arm selection,
  monotone Pareto champion gating, plateau escape, aging-utility XVM arena
  eviction (pinned champion immune to eviction), SHA-256 champion verification,
  and crash-safe JSONL WAL persistence/resume.

Pure Python stdlib + ctypes + ``xlc.py`` (zero third-party deps).
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
XL_SOURCE = REPO_ROOT / "tests" / "persistent_engine.xl"
RUNTIME_DIR = REPO_ROOT / "runtime"

N_STRAT = 8
HIST_N = 32
ARENA_SLOTS = 16

PHASE_NAMES = {
    0: "EXPLORE",
    1: "EXPLOIT",
    2: "VERIFY_HARDEN",
    3: "SAFE_LAND",
    4: "STOP",
}

ACCEPT_NAMES = {
    0: "REJECT",
    1: "ACCEPT_PARETO",
    2: "ACCEPT_SCORE",
    3: "ACCEPT_CHEAPER",
}


def parse_deadline(spec: str | float | int) -> float:
    """Parse deadline specs like ``"24h"``, ``"30m"``, ``"10s"``, ``"250ms"``, or seconds."""
    if isinstance(spec, (int, float)):
        val = float(spec)
        if val <= 0.0:
            raise ValueError(f"deadline must be > 0, got {val}")
        return val
    s = str(spec).strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", s)
    if not m:
        raise ValueError(f"Invalid deadline spec: {spec!r}")
    num = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    val = num * mult
    if val <= 0.0:
        raise ValueError(f"deadline must be > 0, got {spec!r}")
    return val


def _payload_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compile_persistent_engine(out_dir: Optional[Path] = None) -> Tuple[ctypes.CDLL, Path]:
    """Compile ``tests/persistent_engine.xl`` via ``xlc.py`` into ``out_dir`` (or temp)."""
    src_hash = hashlib.sha256(XL_SOURCE.read_bytes()).hexdigest()[:12]
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else Path(tempfile.gettempdir()) / f"xeno_xl_persistent_{src_hash}"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    c_path = target_dir / "persistent_engine.c"
    lib_name = (
        "persistent_engine.dll"
        if sys.platform == "win32"
        else ("libpersistent_engine.dylib" if sys.platform == "darwin" else "libpersistent_engine.so")
    )
    so_path = target_dir / lib_name
    if not so_path.exists():
        subprocess.check_call(
            [sys.executable, str(REPO_ROOT / "xlc.py"), str(XL_SOURCE), "-o", str(c_path)],
            stdout=subprocess.DEVNULL,
        )
        cc = shutil.which("gcc") or shutil.which("clang") or "gcc"
        flags = ["-O2", "-shared"]
        if sys.platform != "win32":
            flags.append("-fPIC")
        subprocess.check_call(
            [cc, *flags, f"-I{RUNTIME_DIR}", str(c_path), "-o", str(so_path), "-lm"]
        )

    lib = ctypes.CDLL(str(so_path))
    lib.xl_persistent_clock_phase_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xl_persistent_clock_phase_i32.restype = ctypes.c_int32

    lib.xl_persistent_ucb1_select_i32.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.xl_persistent_ucb1_select_i32.restype = ctypes.c_int32

    lib.xl_persistent_pareto_accept_i32.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.xl_persistent_pareto_accept_i32.restype = ctypes.c_int32

    lib.xl_persistent_stagnation_slope_f64.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.xl_persistent_stagnation_slope_f64.restype = ctypes.c_double

    lib.xl_persistent_xvm_arena_evict_i32.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_float,
    ]
    lib.xl_persistent_xvm_arena_evict_i32.restype = ctypes.c_int32

    lib.xl_persistent_budget_pace_f64.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.xl_persistent_budget_pace_f64.restype = ctypes.c_double
    return lib, so_path


class PersistentClock:
    """Wall-clock deadline tracker (analog of the Responses API ``clock`` tool)."""

    def __init__(
        self,
        deadline_s: float | str,
        *,
        prior_elapsed_s: float = 0.0,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deadline_s = parse_deadline(deadline_s)
        self.prior_elapsed_s = max(0.0, float(prior_elapsed_s))
        self._now = now_fn
        self._t0 = float(self._now())

    def clock(self) -> Dict[str, Any]:
        elapsed = self.prior_elapsed_s + max(0.0, float(self._now()) - self._t0)
        remaining = max(0.0, self.deadline_s - elapsed)
        progress = min(1.0, elapsed / self.deadline_s) if self.deadline_s > 0 else 1.0
        return {
            "elapsed_s": elapsed,
            "remaining_s": remaining,
            "deadline_s": self.deadline_s,
            "progress": progress,
            "expired": bool(elapsed >= self.deadline_s),
        }


@dataclass
class ArenaSlot:
    slot_id: int
    label: str
    score: float
    cost: float
    score_delta: float
    payload: Any
    sha256: str
    created_elapsed_s: float
    pinned: bool = False


@dataclass
class Strategy:
    name: str
    fn: Callable[[int, str, Any], Tuple[float, float, Any, bool]]


class XenoPersistentEngine:
    """Deadline-driven Persistent Mode runtime backed by XL-compiled C99 kernels."""

    def __init__(
        self,
        deadline: float | str,
        strategies: List[Strategy],
        *,
        min_delta: float = 1e-6,
        explore_c: float = 1.4142135623730951,
        max_plateau: int = 6,
        arena_slots: int = ARENA_SLOTS,
        decay: float = 0.05,
        journal_path: Optional[str | Path] = None,
        prior_elapsed_s: float = 0.0,
        build_dir: Optional[Path] = None,
    ) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required")
        if len(strategies) > N_STRAT:
            raise ValueError(f"At most {N_STRAT} strategies supported by XL kernel")
        self.lib, self.so_path = compile_persistent_engine(build_dir)
        self.backend = "xl-native"
        self.strategies = list(strategies)
        self.deadline_s = parse_deadline(deadline)
        self.clock = PersistentClock(self.deadline_s, prior_elapsed_s=prior_elapsed_s)
        self.min_delta = float(min_delta)
        self.explore_c = float(explore_c)
        self.max_plateau = int(max_plateau)
        self.max_arena_slots = max(2, min(ARENA_SLOTS, int(arena_slots)))
        self.decay = float(decay)
        self.journal_path = Path(journal_path) if journal_path is not None else None

        self.rewards = [0.0] * N_STRAT
        self.visits = [0] * N_STRAT
        self.total_steps = 0
        self.plateau_steps = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.evictions = 0
        self.safe_landed = False
        self.score_history: List[float] = []

        self.champion_score: float = -1.0e30
        self.champion_cost: float = 1.0e30
        self.champion_payload: Any = None
        self.champion_sha256: Optional[str] = None
        self.arena: List[ArenaSlot] = []
        self._next_slot_id = 0

    def clock_phase(self, elapsed_s: float) -> int:
        return int(
            self.lib.xl_persistent_clock_phase_i32(
                float(elapsed_s),
                float(self.deadline_s),
                int(self.plateau_steps),
                int(self.max_plateau),
            )
        )

    def select_arm(self, explore_boost: float = 1.0) -> int:
        r_arr = (ctypes.c_double * N_STRAT)(*self.rewards)
        v_arr = (ctypes.c_int32 * N_STRAT)(*self.visits)
        return int(
            self.lib.xl_persistent_ucb1_select_i32(
                r_arr,
                v_arr,
                int(len(self.strategies)),
                int(max(2, self.total_steps)),
                float(self.explore_c * explore_boost),
            )
        )

    def pareto_accept(
        self, cand_score: float, cand_cost: float, strict_tests_ok: bool
    ) -> int:
        return int(
            self.lib.xl_persistent_pareto_accept_i32(
                float(cand_score),
                float(cand_cost),
                float(self.champion_score),
                float(self.champion_cost),
                float(self.min_delta),
                1 if strict_tests_ok else 0,
            )
        )

    def stagnation_slope(self) -> float:
        tail = self.score_history[-HIST_N:]
        padded = tail + [0.0] * (HIST_N - len(tail))
        h_arr = (ctypes.c_double * HIST_N)(*padded)
        return float(self.lib.xl_persistent_stagnation_slope_f64(h_arr, int(len(tail))))

    def pick_eviction_victim(self, elapsed_s: float) -> int:
        n = len(self.arena)
        if n == 0:
            return -1
        ages = [max(0.0, float(elapsed_s - s.created_elapsed_s)) for s in self.arena]
        deltas = [float(s.score_delta) for s in self.arena]
        pins = [1 if s.pinned else 0 for s in self.arena]
        ages += [0.0] * (ARENA_SLOTS - n)
        deltas += [0.0] * (ARENA_SLOTS - n)
        pins += [1] * (ARENA_SLOTS - n)
        return int(
            self.lib.xl_persistent_xvm_arena_evict_i32(
                (ctypes.c_float * ARENA_SLOTS)(*ages),
                (ctypes.c_float * ARENA_SLOTS)(*deltas),
                (ctypes.c_int32 * ARENA_SLOTS)(*pins),
                int(n),
                float(self.decay),
            )
        )

    def remaining_iters(self, elapsed_s: float, avg_step_s: float) -> float:
        return float(
            self.lib.xl_persistent_budget_pace_f64(
                float(elapsed_s), float(self.deadline_s), float(avg_step_s)
            )
        )

    def _record_arena(
        self,
        label: str,
        score: float,
        cost: float,
        delta: float,
        payload: Any,
        elapsed_s: float,
        *,
        pin: bool = False,
    ) -> None:
        if pin:
            for s in self.arena:
                s.pinned = False
        if len(self.arena) >= self.max_arena_slots:
            victim = self.pick_eviction_victim(elapsed_s)
            if victim >= 0:
                self.arena.pop(victim)
                self.evictions += 1
        sha = _payload_sha256(payload)
        self._next_slot_id += 1
        self.arena.append(
            ArenaSlot(
                slot_id=self._next_slot_id,
                label=label,
                score=float(score),
                cost=float(cost),
                score_delta=float(delta),
                payload=payload,
                sha256=sha,
                created_elapsed_s=float(elapsed_s),
                pinned=pin,
            )
        )

    def _append_wal(self, rec: Dict[str, Any]) -> None:
        if self.journal_path is None:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def verify_champion(self) -> bool:
        if self.champion_sha256 is None:
            return False
        return _payload_sha256(self.champion_payload) == self.champion_sha256

    def run(
        self,
        *,
        max_steps: Optional[int] = None,
        on_safe_land: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run iterative deadline-driven optimization until deadline expires or max_steps."""
        t_start = time.monotonic()
        while True:
            if max_steps is not None and self.total_steps >= max_steps:
                break
            ck = self.clock.clock()
            phase = self.clock_phase(ck["elapsed_s"])
            if phase == 4:  # STOP
                break
            if phase == 3 and self.safe_landed:
                # Hold verified champion during final SAFE_LAND window.
                break

            phase_name = PHASE_NAMES[phase]
            explore_boost = 1.5 if phase == 0 else (0.5 if phase == 2 else 1.0)
            arm_idx = self.select_arm(explore_boost=explore_boost)
            strat = self.strategies[arm_idx]

            cand_score, cand_cost, cand_payload, tests_ok = strat.fn(
                self.total_steps, phase_name, self.champion_payload
            )
            prev_best = self.champion_score
            verdict = self.pareto_accept(cand_score, cand_cost, tests_ok)
            accepted = verdict > 0
            delta = float(cand_score - prev_best) if prev_best > -1.0e29 else float(cand_score)

            # Bounded reward in [0, 1] for stable UCB1 across scales.
            if accepted:
                reward = 1.0 if verdict == 1 else (0.85 if verdict == 2 else 0.7)
            elif tests_ok:
                reward = 0.1
            else:
                reward = 0.0

            self.total_steps += 1
            self.visits[arm_idx] += 1
            self.rewards[arm_idx] += reward

            ck_after = self.clock.clock()
            if accepted:
                self.champion_score = float(cand_score)
                self.champion_cost = float(cand_cost)
                self.champion_payload = cand_payload
                self.champion_sha256 = _payload_sha256(cand_payload)
                self.accepted_steps += 1
                self.plateau_steps = 0
                self._record_arena(
                    strat.name,
                    cand_score,
                    cand_cost,
                    max(0.0, delta),
                    cand_payload,
                    ck_after["elapsed_s"],
                    pin=True,
                )
            else:
                self.rejected_steps += 1
                self.plateau_steps += 1
                if tests_ok:
                    self._record_arena(
                        strat.name,
                        cand_score,
                        cand_cost,
                        delta,
                        cand_payload,
                        ck_after["elapsed_s"],
                        pin=False,
                    )

            self.score_history.append(self.champion_score)
            self._append_wal(
                {
                    "type": "step",
                    "step": self.total_steps,
                    "phase": phase_name,
                    "arm": arm_idx,
                    "strategy": strat.name,
                    "cand_score": float(cand_score),
                    "cand_cost": float(cand_cost),
                    "tests_ok": bool(tests_ok),
                    "verdict": ACCEPT_NAMES[verdict],
                    "champion_score": self.champion_score,
                    "champion_cost": self.champion_cost,
                    "champion_sha256": self.champion_sha256,
                    "champion_payload": self.champion_payload if accepted else None,
                    "rewards": list(self.rewards),
                    "visits": list(self.visits),
                    "plateau_steps": self.plateau_steps,
                    "elapsed_s": ck_after["elapsed_s"],
                }
            )
            if phase == 3:
                self.safe_landed = True
                break

        # Guaranteed SAFE_LAND integrity check before exit.
        self.safe_landed = True
        summary = self.summary()
        summary["wall_s"] = max(0.0, time.monotonic() - t_start)
        summary["champion_verified"] = self.verify_champion()
        if on_safe_land is not None:
            on_safe_land(summary)
        self._append_wal({"type": "safe_land", **summary})
        return summary

    @classmethod
    def resume_from_journal(
        cls,
        journal_path: str | Path,
        deadline: float | str,
        strategies: List[Strategy],
        **kwargs: Any,
    ) -> "XenoPersistentEngine":
        """Reconstruct state from JSONL WAL and resume with preserved champion & elapsed time."""
        jp = Path(journal_path)
        prior_elapsed = 0.0
        last_step: Optional[Dict[str, Any]] = None
        last_payload: Any = None
        last_sha: Optional[str] = None
        score_hist: List[float] = []
        accepted = 0
        rejected = 0

        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "step":
                last_step = rec
                prior_elapsed = float(rec.get("elapsed_s", prior_elapsed))
                score_hist.append(float(rec["champion_score"]))
                if rec.get("verdict") != "REJECT":
                    accepted += 1
                    last_payload = rec.get("champion_payload")
                    last_sha = rec.get("champion_sha256")
                else:
                    rejected += 1

        eng = cls(
            deadline=deadline,
            strategies=strategies,
            journal_path=jp,
            prior_elapsed_s=prior_elapsed,
            **kwargs,
        )
        if last_step is not None:
            eng.total_steps = int(last_step["step"])
            eng.rewards = [float(x) for x in last_step["rewards"]]
            eng.visits = [int(x) for x in last_step["visits"]]
            eng.plateau_steps = int(last_step["plateau_steps"])
            eng.accepted_steps = accepted
            eng.rejected_steps = rejected
            eng.score_history = score_hist
            eng.champion_score = float(last_step["champion_score"])
            eng.champion_cost = float(last_step["champion_cost"])
            eng.champion_payload = last_payload
            eng.champion_sha256 = last_sha
            if last_payload is not None:
                eng._record_arena(
                    "resumed_champion",
                    eng.champion_score,
                    eng.champion_cost,
                    0.0,
                    last_payload,
                    prior_elapsed,
                    pin=True,
                )
        return eng

    def summary(self) -> Dict[str, Any]:
        ck = self.clock.clock()
        return {
            "backend": self.backend,
            "total_steps": self.total_steps,
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "evictions": self.evictions,
            "arena_used": len(self.arena),
            "champion_score": self.champion_score,
            "champion_cost": self.champion_cost,
            "champion_sha256": self.champion_sha256,
            "stagnation_slope": self.stagnation_slope(),
            "elapsed_s": ck["elapsed_s"],
            "deadline_s": ck["deadline_s"],
            "progress": ck["progress"],
            "safe_landed": self.safe_landed,
            "visits": dict(zip((s.name for s in self.strategies), self.visits)),
        }


def _demo(deadline: str) -> int:
    rng = random.Random(2026)

    def _make_arm(name: str, base_score: float, base_cost: float, fail_rate: float) -> Strategy:
        def _run(step: int, phase: str, _champ: Any) -> Tuple[float, float, Any, bool]:
            time.sleep(0.008)
            score = base_score + rng.uniform(-0.03, 0.05) + min(0.15, step * 0.002)
            cost = max(0.2, base_cost + rng.uniform(-0.1, 0.1))
            ok = rng.random() >= fail_rate
            return score, cost, {"strategy": name, "step": step, "phase": phase}, ok

        return Strategy(name, _run)

    strategies = [
        _make_arm("naive_scan", 0.50, 2.0, 0.0),
        _make_arm("spear_slab_fast", 0.82, 0.9, 0.05),
        _make_arm("broken_regression", 0.99, 0.5, 0.90),  # mostly fails strict gate
        _make_arm("sam_look_tree", 0.78, 1.0, 0.02),
    ]
    eng = XenoPersistentEngine(deadline=deadline, strategies=strategies, arena_slots=6)
    res = eng.run()
    print(json.dumps(res, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Native Xeno-lang XL Persistent Mode runner")
    ap.add_argument("--deadline", default="0.25s", help="Deadline (e.g. 24h, 30m, 10s, 250ms)")
    ap.add_argument("--demo", action="store_true", help="Run demo loop with UCB1 & Pareto gate")
    args = ap.parse_args()
    if args.demo:
        return _demo(args.deadline)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
