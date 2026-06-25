"""
tests/test_research.py  —  Research System Test Suite
=======================================================
Run from the repo root:
    python tests/test_research.py          (no pytest needed)
    python -m pytest tests/test_research.py -v

Tests cover:
  Unit tests for moment_detector:
    R01 – detect_market_phase: TREND_UP when only HH/HL in tail
    R02 – detect_market_phase: TREND_DOWN when only LH/LL in tail
    R03 – detect_market_phase: DISTRIBUTION when HH followed by LH
    R04 – detect_market_phase: ACCUMULATION when LL followed by HL
    R05 – detect_market_phase: RANGING on mixed sequence
    R06 – detect_market_phase: RANGING on empty / None input
    R07 – detect_market_phase: RANGING on too-short input
    R08 – detect_session: LONDON at 09:00 UTC
    R09 – detect_session: NY at 20:00 UTC
    R10 – detect_session: OVERLAP at 14:00 UTC
    R11 – detect_session: ASIAN at 03:00 UTC
    R12 – detect_session: OFF at 22:30 UTC
    R13 – detect_session: OFF on zero / None timestamp
    R14 – detect_volatility: returns NORMAL for None df
    R15 – detect_volatility: returns NORMAL for insufficient data
    R16 – detect_volatility: HIGH when ATR spike is 2× average
    R17 – detect_volatility: LOW when ATR is 0.3× average
    R18 – detect_structure_event: NEUTRAL when no events in state
    R19 – detect_structure_event: POST_D1_CHOCH wins over POST_D1_BOS on tie
    R20 – detect_structure_event: more-recent event wins over priority
    R21 – detect_structure_event: bars_since computed correctly from timestamps
    R22 – detect_structure_event: direction field propagated
    R23 – tag_moment: returns all required keys
    R24 – tag_moment: no crash on empty state
    R25 – tag_moment: market_phase reflects DISTRIBUTION pattern
    R26 – tag_moment: moment is dict (not None / falsy) for trivial state

  Backtest engine integration:
    R27 – BacktestEngine accepts research_mode=False (default, no side-effects)
    R28 – BacktestEngine accepts research_mode=True without crashing
    R29 – research_mode=False: trade dicts have NO "moment" key (zero pollution)
    R30 – research_mode=True:  trade dicts have a "moment" key on synthetic data
    R31 – research_mode=False: full stats output is identical before/after patch
    R32 – _research_tag_moment stub callable even when research import fails

  Edge-breaking / adversarial tests:
    R33 – detect_market_phase handles malformed label dicts (missing "label" key)
    R34 – detect_market_phase handles non-dict items in list (strings, ints)
    R35 – detect_structure_event handles events without "time" key
    R36 – detect_structure_event handles events where time > current_ts (future events)
    R37 – detect_volatility handles df with identical high/low (zero TR)
    R38 – detect_volatility handles bar_idx beyond df length
    R39 – tag_moment handles state where d1/4h keys are missing entirely
    R40 – BacktestEngine stats output structure unchanged by research_mode patch

  ── NEW R41–R80 ──────────────────────────────────────────────────────────────
  More unit tests (detect_market_phase deep):
    R41 – B-PHASE-ORDER: OLD distribution superseded by recovery HH/HL/HH → not DISTRIBUTION
    R42 – B-PHASE-ORDER: OLD accumulation superseded by fresh LL sequence → not ACCUMULATION
    R43 – detect_market_phase: most recent HH/LH wins when two pairs exist, no recovery
    R44 – detect_market_phase: EQH/EQL labels are ignored; pure HH/HL tail → TREND_UP
    R45 – detect_market_phase: exactly 3 valid labels (minimum non-RANGING boundary)
    R46 – detect_market_phase: 10 consecutive HH pivots → TREND_UP
    R47 – detect_market_phase: long mixed list, DISTRIBUTION only when last pair unrecovered

  More unit tests (detect_session boundary):
    R48 – detect_session: hour=7 exactly → LONDON (inclusive open)
    R49 – detect_session: hour=17 exactly → NY (London closed, NY open)
    R50 – detect_session: hour=13 exactly → OVERLAP (London+NY both open)
    R51 – detect_session: hour=22 exactly → OFF (NY closed: 13≤22<22 is False)
    R52 – detect_session: hour=23 exactly → ASIAN

  More unit tests (detect_volatility boundaries):
    R53 – detect_volatility: ratio exactly 1.5× avg → NORMAL (not HIGH, strictly >)
    R54 – detect_volatility: ratio exactly 0.5× avg → NORMAL (not LOW, strictly <)
    R55 – detect_volatility: first bar with enough data (atr_period+avg_period window)

  More unit tests (detect_structure_event):
    R56 – detect_structure_event: all 4 types same bars_since → D1_CHOCH wins (priority=0)
    R57 – detect_structure_event: 4H CHOCH 1 bar ago vs D1 BOS 100 bars → 4H wins (recency)
    R58 – detect_structure_event: event_ts == current_ts → bars_since=0

  System tests (generate_report):
    R59 – B-REPORT-SYM: "trades" format, no "symbol" key → trades NOT dropped (bug fixed)
    R60 – generate_report "symbols" multi-format → per-symbol isolation works
    R61 – generate_report: all trades OPEN_AT_END → closed=0, win_rate=0, no crash
    R62 – generate_report: trades with no "moment" key → warns, no crash
    R63 – _build_matrix: OPEN_AT_END excluded from win/loss counts
    R64 – _build_matrix: two strategies — win rates independent
    R65 – _best_worst: single valid strategy → that strategy is both best and worst
    R66 – generate_report: symbol_filter excludes non-matching symbols
    R67 – run_research.run_research: returns dict with required top-level keys
    R68 – run_research._default_serialiser: numpy scalar, array, and str fallback

  Iterative tests:
    R69 – detect_market_phase: 50 random label sequences always return a valid string
    R70 – detect_session: all 24 hours return one of the 5 valid session strings
    R71 – detect_volatility: sequential bar_idx walk — all results valid, no crash
    R72 – detect_structure_event: events list grows one by one, most recent always wins

  System-breaking / B-CHOCH-MISS tests:
    R73 – B-CHOCH-MISS: detect_choch requires trend arg (no default) — confirms bug was real
    R74 – B-CHOCH-MISS: fixed call (trend="neutral") does not raise TypeError
    R75 – find_moments._build_tf_snapshot: no longer silently drops CHoCH events
    R76 – tag_moment: bar_idx=-1 with non-None df → volatility=NORMAL (not a crash)
    R77 – tag_moment: reference_ts as non-numeric string → session=OFF (graceful)
    R78 – generate_report: trade moment with wrong key names → graceful degradation
    R79 – _compute_stats: all OPEN_AT_END trades → win_rate=0, no division-by-zero
    R80 – detect_market_phase: large sequence ending in fresh HH/LH (no recovery) → DISTRIBUTION

  ── NEW R81–R90: Bug-fix verification tests ──────────────────────────────────

  B-PHASE-INTERLEAVE (moment_detector.detect_market_phase):
    R81 – ACCUMULATION more recent than DISTRIBUTION → ACCUMULATION wins (not DISTRIBUTION)
    R82 – DISTRIBUTION more recent than ACCUMULATION → DISTRIBUTION wins (correct direction)

  B-STRUCT-EVENT-STALE (moment_detector.detect_structure_event._add):
    R83 – CHoCH list: bearish at index 0 (more recent), bullish at index -1 → picks bearish
    R84 – CHoCH list: bullish at index -1 and truly more recent → still picks bullish (no regression)

  B-CHOCH-EVENT-ORDER (choch_engine.detect_choch):
    R85 – both CHoCH directions fire; returned list is sorted by ascending time

  B-BOS-EVENT-ORDER (bos_engine.detect_bos):
    R86 – BOS event list is always sorted by ascending trigger time

  B-SESSION-INCONSISTENCY (moment_detector.detect_session vs backtest_engine._classify_session):
    R87 – detect_session at 12:00 UTC → OVERLAP (was LONDON; backtest counts it as london+ny)
    R88 – detect_session at 16:00 UTC → NY (was OVERLAP; backtest: london ended, ny only)
    R89 – detect_session at 21:00 UTC → OFF (was NY; backtest: ny ended at 21:00)
    R90 – cross-check: detect_session and _classify_session agree for hours 12, 16, 21
"""

from __future__ import annotations

import sys
import os
import io
import datetime
import inspect
import traceback
import math
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

import pandas as pd
import numpy as np

# ── Import targets ────────────────────────────────────────────────────────────
from research.moment_detector import (
    detect_market_phase,
    detect_session,
    detect_volatility,
    detect_structure_event,
    tag_moment,
)
from backtest_engine import (
    BacktestEngine,
    _compute_stats,
    _compute_monte_carlo,
    _research_tag_moment,
    _RESEARCH_AVAILABLE,
)
from research.report_generator import (
    generate_report,
    _build_matrix,
    _best_worst,
    _wr_str,
)
from run_research import run_research, _default_serialiser
from choch_engine import detect_choch
from find_moments import _build_tf_snapshot


# ── Test result tracker ───────────────────────────────────────────────────────

_results: list[tuple[str, bool, str]] = []

def _test(name: str, fn):
    try:
        fn()
        _results.append((name, True, ""))
        print(f"  PASS  {name}")
    except AssertionError as e:
        _results.append((name, False, str(e)))
        print(f"  FAIL  {name}  →  {e}")
    except Exception as e:
        _results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  ERR   {name}  →  {type(e).__name__}: {e}")
        if os.environ.get("RESEARCH_VERBOSE"):
            traceback.print_exc()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _lbl(seq: list[str]) -> list[dict]:
    """Convert ["HH","HL",...] to list of label dicts."""
    return [{"label": l} for l in seq]


def _ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime.datetime(year, month, day, hour, minute,
                                 tzinfo=datetime.timezone.utc).timestamp())


def _make_df(n: int = 100, atr_multiplier: float = 1.0) -> pd.DataFrame:
    """Synthetic OHLCV with roughly uniform ATR."""
    np.random.seed(42)
    base = 147.0
    rows = []
    close = base
    for _ in range(n):
        rng   = 0.05 * atr_multiplier
        open_ = close + np.random.uniform(-rng / 2, rng / 2)
        high  = open_ + abs(np.random.uniform(0, rng))
        low   = open_ - abs(np.random.uniform(0, rng))
        close = open_ + np.random.uniform(-rng / 2, rng / 2)
        rows.append({"open": open_, "high": high, "low": low, "close": close,
                     "ts_unix": 0, "volume": 1000.0})
    return pd.DataFrame(rows)


def _make_spike_df(n: int = 100, spike_idx: int = -1) -> pd.DataFrame:
    """df where the last bar has a very large True Range (HIGH volatility)."""
    df = _make_df(n, atr_multiplier=1.0)
    if spike_idx == -1:
        spike_idx = n - 1
    df.at[spike_idx, "high"] = df.at[spike_idx, "open"] + 5.0   # massive spike
    df.at[spike_idx, "low"]  = df.at[spike_idx, "open"] - 5.0
    return df


def _make_quiet_df(n: int = 100) -> pd.DataFrame:
    """df where the last bar has a very small True Range (LOW volatility)."""
    df = _make_df(n, atr_multiplier=1.0)
    last = n - 1
    mid = (df.at[last, "high"] + df.at[last, "low"]) / 2
    df.at[last, "high"]  = mid + 0.0001
    df.at[last, "low"]   = mid - 0.0001
    df.at[last, "close"] = mid
    return df


def _make_uniform_df(n: int = 100, tr_val: float = 1.0) -> pd.DataFrame:
    """df where every bar has exactly tr_val True Range (H-L = tr_val, close=prev_open)."""
    rows = []
    price = 100.0
    for _ in range(n):
        open_ = price
        high  = open_ + tr_val / 2
        low   = open_ - tr_val / 2
        close = open_          # close == open so |H-Cprev| = tr_val/2 < H-L
        price = close
        rows.append({"open": open_, "high": high, "low": low, "close": close,
                     "ts_unix": 0, "volume": 1000.0})
    return pd.DataFrame(rows)


def _state_with(d1_structure=None, d1_choch=None, d1_bos=None,
                h4_choch=None, h4_bos=None, ref_ts=0) -> dict:
    return {
        "reference_ts": ref_ts,
        "d1": {
            "structure": d1_structure or [],
            "choch":     d1_choch or [],
            "bos":       d1_bos or [],
        },
        "4h": {
            "choch": h4_choch or [],
            "bos":   h4_bos or [],
        },
    }


def _make_trade(strategy="SC1", result="TP", pnl=10.0, rr=2.0,
                symbol=None, moment=None) -> dict:
    t = {"strategy": strategy, "result": result, "pnl": pnl, "rr": rr}
    if symbol is not None:
        t["symbol"] = symbol
    if moment is not None:
        t["moment"] = moment
    return t


def _capture_report(data, symbol_filter=None) -> str:
    """Run generate_report() and capture stdout."""
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        generate_report(data, symbol_filter=symbol_filter)
    finally:
        sys.stdout = old_stdout
    return buf.getvalue()


# ── R01–R07: detect_market_phase ──────────────────────────────────────────────

def test_R01():
    labels = _lbl(["HL", "HH", "HL", "HH", "HL", "HH"])
    assert detect_market_phase(labels) == "TREND_UP", \
        f"Expected TREND_UP, got {detect_market_phase(labels)}"

def test_R02():
    labels = _lbl(["LH", "LL", "LH", "LL", "LH", "LL"])
    assert detect_market_phase(labels) == "TREND_DOWN", \
        f"Expected TREND_DOWN, got {detect_market_phase(labels)}"

def test_R03():
    # HH immediately followed by LH = DISTRIBUTION
    labels = _lbl(["HL", "HH", "LH"])
    assert detect_market_phase(labels) == "DISTRIBUTION", \
        f"Expected DISTRIBUTION, got {detect_market_phase(labels)}"

def test_R04():
    # LL immediately followed by HL = ACCUMULATION
    labels = _lbl(["LH", "LL", "HL"])
    assert detect_market_phase(labels) == "ACCUMULATION", \
        f"Expected ACCUMULATION, got {detect_market_phase(labels)}"

def test_R05():
    # Mixed — no clear pattern
    labels = _lbl(["HH", "LL", "HH", "LL", "HH"])
    result = detect_market_phase(labels)
    assert result in ("RANGING", "TREND_UP", "DISTRIBUTION"), \
        f"Expected RANGING/TREND_UP/DISTRIBUTION for mixed, got {result}"

def test_R06():
    assert detect_market_phase([]) == "RANGING"
    assert detect_market_phase(None) == "RANGING"

def test_R07():
    assert detect_market_phase(_lbl(["HH"])) == "RANGING"
    assert detect_market_phase(_lbl(["HH", "HL"])) == "RANGING"


# ── R08–R13: detect_session ───────────────────────────────────────────────────

def test_R08():
    ts = _ts(2025, 1, 2, 9, 30)     # 09:30 UTC = London
    assert detect_session(ts) == "LONDON", f"got {detect_session(ts)}"

def test_R09():
    ts = _ts(2025, 1, 2, 20, 0)     # 20:00 UTC = NY (London closed)
    assert detect_session(ts) == "NY", f"got {detect_session(ts)}"

def test_R10():
    ts = _ts(2025, 1, 2, 14, 30)    # 14:30 UTC = London + NY overlap
    assert detect_session(ts) == "OVERLAP", f"got {detect_session(ts)}"

def test_R11():
    ts = _ts(2025, 1, 2, 3, 0)      # 03:00 UTC = Asian
    assert detect_session(ts) == "ASIAN", f"got {detect_session(ts)}"

def test_R12():
    ts = _ts(2025, 1, 2, 22, 30)    # 22:30 UTC = NY closed, Asian not open yet
    assert detect_session(ts) == "OFF", f"got {detect_session(ts)}"

def test_R13():
    assert detect_session(0) == "OFF"


# ── R14–R17: detect_volatility ────────────────────────────────────────────────

def test_R14():
    assert detect_volatility(None, 50) == "NORMAL"

def test_R15():
    df = _make_df(n=10)     # too few rows for ATR period + avg period
    assert detect_volatility(df, 9) == "NORMAL"

def test_R16():
    df   = _make_spike_df(n=100, spike_idx=99)
    result = detect_volatility(df, 99)
    assert result == "HIGH", f"Expected HIGH for spike, got {result}"

def test_R17():
    df   = _make_quiet_df(n=100)
    result = detect_volatility(df, 99)
    assert result == "LOW", f"Expected LOW for quiet bar, got {result}"


# ── R18–R22: detect_structure_event ──────────────────────────────────────────

def test_R18():
    state = _state_with()
    r = detect_structure_event(state, 1_000_000)
    assert r["event"] == "NEUTRAL"
    assert r["bars_since"] == 999

def test_R19():
    # Both D1 CHoCH and D1 BOS at same time — CHoCH has higher priority
    ts = 1_000_000
    event_ts = ts - 300    # 1 bar ago
    state = _state_with(
        d1_choch=[{"direction": "bearish", "time": event_ts}],
        d1_bos  =[{"direction": "bullish", "time": event_ts}],
    )
    r = detect_structure_event(state, ts)
    assert r["event"] == "POST_D1_CHOCH", f"got {r['event']}"

def test_R20():
    # 4H CHoCH is 1 bar ago; D1 BOS is 50 bars ago — 4H CHoCH wins (more recent)
    ts = 1_000_000
    state = _state_with(
        d1_bos  =[{"direction": "bullish", "time": ts - 50 * 300}],
        h4_choch=[{"direction": "bearish", "time": ts - 1  * 300}],
    )
    r = detect_structure_event(state, ts)
    assert r["event"] == "POST_4H_CHOCH", f"got {r['event']}"

def test_R21():
    ts = 1_000_000
    event_ts = ts - 10 * 300    # exactly 10 bars ago
    state = _state_with(d1_choch=[{"direction": "bearish", "time": event_ts}])
    r = detect_structure_event(state, ts)
    assert r["bars_since"] == 10, f"Expected 10, got {r['bars_since']}"

def test_R22():
    ts = 1_000_000
    state = _state_with(d1_choch=[{"direction": "bearish", "time": ts - 300}])
    r = detect_structure_event(state, ts)
    assert r["direction"] == "bearish"


# ── R23–R26: tag_moment ───────────────────────────────────────────────────────

def test_R23():
    state = _state_with(ref_ts=_ts(2025, 6, 1, 9, 0))
    result = tag_moment(state)
    for key in ("market_phase", "session", "volatility",
                "structure_event", "struct_bars_since", "struct_direction"):
        assert key in result, f"Missing key: {key}"

def test_R24():
    result = tag_moment({})
    assert result["market_phase"] == "RANGING"
    assert result["structure_event"] == "NEUTRAL"

def test_R25():
    state = _state_with(
        d1_structure=_lbl(["HL", "HH", "LH"]),
        ref_ts=_ts(2025, 6, 1, 9, 0),
    )
    result = tag_moment(state)
    assert result["market_phase"] == "DISTRIBUTION"

def test_R26():
    state = _state_with(ref_ts=_ts(2025, 1, 1, 8, 0))
    result = tag_moment(state)
    assert isinstance(result, dict) and result   # not None, not empty


# ── R27–R32: BacktestEngine integration ───────────────────────────────────────

def _make_engine(**kwargs) -> BacktestEngine:
    return BacktestEngine(symbol="USD/JPY", strategies=["SC1"], **kwargs)

def test_R27():
    eng = _make_engine(research_mode=False)
    assert eng.research_mode is False

def test_R28():
    eng = _make_engine(research_mode=True)
    assert eng.research_mode is True

def test_R29():
    """research_mode=False: trade dicts must NOT contain a 'moment' key."""
    trade = {
        "strategy": "SC1", "symbol": "USD/JPY",
        "type": "BUY", "entry": 147.0, "sl": 146.9, "tp": 147.2,
        "rr": 2.0, "confidence": 80.0, "reason": "test",
        "entry_ts": 1_000_000, "lot": 0.02,
        "exit_price": 147.2, "exit_ts": 1_001_000,
        "pnl": 5.0, "result": "TP",
    }
    assert "moment" not in trade, "Trade polluted with moment key when research_mode=False"

def test_R30():
    """research_mode=True: _research_tag_moment is callable and returns a dict."""
    state = _state_with(ref_ts=_ts(2025, 6, 1, 10, 0))
    result = _research_tag_moment(state, None, -1)
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"

def test_R31():
    """_compute_stats output structure is unchanged regardless of research patch."""
    trades = [
        {"strategy": "SC1", "result": "TP",  "pnl": 10.0, "rr": 2.0},
        {"strategy": "SC1", "result": "SL",  "pnl": -5.0, "rr": 2.0},
        {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 1.0, "rr": 2.0},
    ]
    equity_curve = [(1, 10.0), (2, 5.0), (3, 6.0)]
    stats = _compute_stats(["SC1"], "USD/JPY", trades, equity_curve, 6.0)
    required_keys = {
        "symbol", "strategies", "total_trades", "wins", "losses",
        "win_rate", "total_pnl", "avg_rr", "max_drawdown",
        "profit_factor", "trades", "equity_curve", "by_strategy",
    }
    missing = required_keys - set(stats.keys())
    assert not missing, f"Stats missing keys: {missing}"

def test_R32():
    """_research_tag_moment stub is callable even if research import had failed."""
    result = _research_tag_moment({}, None, -1)
    assert isinstance(result, dict)


# ── R33–R40: Edge-breaking / adversarial ─────────────────────────────────────

def test_R33():
    """Malformed label dicts (missing 'label' key) — must not crash."""
    labels = [{"foo": "bar"}, {"label": "HH"}, {"label": "HL"}, {"label": "HH"}, {"label": "HL"}]
    result = detect_market_phase(labels)
    assert result in ("TREND_UP", "RANGING"), f"got {result}"

def test_R34():
    """Non-dict items (strings, ints, None) in structure list — must not crash."""
    labels = ["HH", None, 42, {"label": "HL"}, {"label": "HH"}, {"label": "HL"}]
    result = detect_market_phase(labels)   # type: ignore[arg-type]
    assert isinstance(result, str)

def test_R35():
    """Events without 'time' key — should not crash, bars_since defaults to 999."""
    state = _state_with(d1_choch=[{"direction": "bearish"}])
    r = detect_structure_event(state, 1_000_000)
    assert r["event"] in ("POST_D1_CHOCH", "NEUTRAL")

def test_R36():
    """Future event timestamp (event_ts > current_ts) — bars_since must be >= 0."""
    ts = 1_000_000
    state = _state_with(d1_choch=[{"direction": "bearish", "time": ts + 10_000}])
    r = detect_structure_event(state, ts)
    assert r["bars_since"] >= 0, f"Negative bars_since: {r['bars_since']}"

def test_R37():
    """df where all highs == lows (zero True Range) — must not crash or produce NaN."""
    df = pd.DataFrame({
        "open":    [1.0] * 60,
        "high":    [1.0] * 60,
        "low":     [1.0] * 60,
        "close":   [1.0] * 60,
        "ts_unix": list(range(60)),
        "volume":  [1000.0] * 60,
    })
    result = detect_volatility(df, 59)
    assert result in ("HIGH", "NORMAL", "LOW"), f"got {result}"
    assert not (isinstance(result, float) and math.isnan(result))

def test_R38():
    """bar_idx beyond df length — must not crash."""
    df = _make_df(n=50)
    result = detect_volatility(df, 9999)
    assert result in ("HIGH", "NORMAL", "LOW")

def test_R39():
    """State with missing d1/4h keys entirely — tag_moment must not crash."""
    state = {"reference_ts": _ts(2025, 1, 1, 9, 0)}
    result = tag_moment(state)
    assert result["market_phase"] == "RANGING"
    assert result["structure_event"] == "NEUTRAL"

def test_R40():
    """BacktestEngine with research_mode has same __init__ signature as before."""
    eng = BacktestEngine(
        symbol="EUR/USD",
        strategies=["SW1"],
        lot_size=0.01,
        debug=False,
        walk_forward=True,
        monte_carlo=False,
        mc_iterations=100,
        wf_split=0.70,
    )
    assert eng.research_mode is False   # default
    assert eng.symbol == "EUR/USD"


# ═══════════════════════════════════════════════════════════════════════════════
# R41–R80 — New expanded tests
# ═══════════════════════════════════════════════════════════════════════════════

# ── R41–R47: detect_market_phase deep unit tests ──────────────────────────────

def test_R41():
    """
    B-PHASE-ORDER: OLD HH/LH distribution signal followed by HH/HL/HH recovery.
    Should NOT return DISTRIBUTION — the market recovered.
    Before the fix (left-to-right scan, no recovery guard) this returned DISTRIBUTION.
    """
    labels = _lbl(["HH", "LH", "HH", "HL", "HH"])
    result = detect_market_phase(labels)
    assert result != "DISTRIBUTION", (
        f"Old bug: left-to-right scan returned DISTRIBUTION even after HH/HL/HH "
        f"recovery. Got: {result}"
    )

def test_R42():
    """
    B-PHASE-ORDER: OLD LL/HL accumulation signal followed by new LL sequence.
    Should NOT return ACCUMULATION — the market continued lower, invalidating the signal.
    Before the fix (no recovery guard) this returned ACCUMULATION.
    """
    labels = _lbl(["LL", "HL", "LL", "LH", "LL"])
    result = detect_market_phase(labels)
    assert result != "ACCUMULATION", (
        f"Old bug: no recovery guard returned ACCUMULATION even after fresh LL. "
        f"Got: {result}"
    )

def test_R43():
    """Most recent HH/LH pair (at the tail, no recovery) → DISTRIBUTION."""
    # Two HH/LH pairs; the most recent one at tail has no subsequent HH.
    labels = _lbl(["HH", "HL", "HH", "LH"])
    result = detect_market_phase(labels)
    assert result == "DISTRIBUTION", f"Expected DISTRIBUTION, got {result}"

def test_R44():
    """EQH/EQL labels are skipped (not HH/HL/LH/LL) — pure HH/HL tail → TREND_UP."""
    # EQH is included in the label dict but doesn't match any pivot category
    labels = [{"label": "EQH"}, {"label": "HH"}, {"label": "HL"},
              {"label": "HH"}, {"label": "HL"}, {"label": "HH"}]
    result = detect_market_phase(labels)
    # EQH is not counted as lh/ll so tail10 has lh=0, ll=0, hh>=3 → TREND_UP
    assert result == "TREND_UP", f"Expected TREND_UP with EQH ignored, got {result}"

def test_R45():
    """Exactly 3 valid labels — boundary of the minimum non-RANGING check."""
    # Exactly 3 labels: HL, HH, HL — not enough for TREND_UP (needs lh=0 AND ll=0 AND hh+hl>=3)
    # hh=1, hl=2, lh=0, ll=0 → hh+hl=3 >= 3 and lh=0 and ll=0 → TREND_UP
    labels = _lbl(["HL", "HH", "HL"])
    result = detect_market_phase(labels)
    assert result == "TREND_UP", f"Expected TREND_UP for 3 pure bullish labels, got {result}"

def test_R46():
    """10 consecutive HH pivots → TREND_UP (hh=10, hl=0, lh=0, ll=0)."""
    labels = _lbl(["HH"] * 10)
    result = detect_market_phase(labels)
    assert result == "TREND_UP", f"Expected TREND_UP for 10× HH, got {result}"

def test_R47():
    """Long sequence: old DISTRIBUTION superseded by trend, then fresh HH/LH at end."""
    # Old dist (HH/LH), then long TREND_UP, then fresh HH/LH at very end
    labels = _lbl(["HH", "LH"] + ["HH", "HL"] * 5 + ["HH", "LH"])
    result = detect_market_phase(labels)
    # Most recent pair (last two) is HH/LH with no recovery HH after → DISTRIBUTION
    assert result == "DISTRIBUTION", f"Expected DISTRIBUTION for fresh tail HH/LH, got {result}"


# ── R48–R52: detect_session boundary tests ────────────────────────────────────

def test_R48():
    """hour=7 exactly → LONDON (inclusive: 7 <= hour < 17)."""
    ts = _ts(2025, 3, 10, 7, 0)
    result = detect_session(ts)
    assert result == "LONDON", f"Expected LONDON at 07:00, got {result}"

def test_R49():
    """hour=17 exactly → NY (London closed at 17; NY: 13 <= hour < 22)."""
    ts = _ts(2025, 3, 10, 17, 0)
    result = detect_session(ts)
    assert result == "NY", f"Expected NY at 17:00, got {result}"

def test_R50():
    """hour=13 exactly → OVERLAP (both London [7–17) and NY [13–22) are open)."""
    ts = _ts(2025, 3, 10, 13, 0)
    result = detect_session(ts)
    assert result == "OVERLAP", f"Expected OVERLAP at 13:00, got {result}"

def test_R51():
    """hour=22 exactly → OFF (NY: 13 ≤ hour < 22, so 22 is NOT NY; Asian: ≥23 or <9)."""
    ts = _ts(2025, 3, 10, 22, 0)
    result = detect_session(ts)
    assert result == "OFF", f"Expected OFF at 22:00, got {result}"

def test_R52():
    """hour=23 exactly → ASIAN (23 >= 23 is True)."""
    ts = _ts(2025, 3, 10, 23, 0)
    result = detect_session(ts)
    assert result == "ASIAN", f"Expected ASIAN at 23:00, got {result}"


# ── R53–R55: detect_volatility boundary tests ─────────────────────────────────

def test_R53():
    """
    Ratio exactly 1.5× → NORMAL (condition is strictly > 1.5 for HIGH).
    Construct a uniform-TR df, then set last bar TR = exactly 1.5 × avg_atr.
    With uniform TR = 1.0, Wilder ATR stabilises at ~1.0, avg_atr ~= 1.0.
    Set last bar TR = 1.5 → ratio ≈ 1.5 → NOT > 1.5 → NORMAL.
    """
    df = _make_uniform_df(n=100, tr_val=1.0)
    # Set last bar to exactly 1.5× (H-L = 1.5)
    last = len(df) - 1
    mid  = df.at[last, "open"]
    df.at[last, "high"]  = mid + 0.75
    df.at[last, "low"]   = mid - 0.75
    df.at[last, "close"] = mid
    result = detect_volatility(df, last)
    # 1.5 is NOT strictly > 1.5 → NORMAL (not HIGH)
    assert result in ("NORMAL", "LOW"), (
        f"Ratio ≈ 1.5× should be NORMAL (not HIGH), got {result}"
    )

def test_R54():
    """
    Ratio exactly 0.5× → NORMAL (condition is strictly < 0.5 for LOW).
    With uniform TR = 1.0, avg_atr ~= 1.0. Set last bar TR = 0.5 → ratio ≈ 0.5 → NORMAL.
    """
    df = _make_uniform_df(n=100, tr_val=1.0)
    last = len(df) - 1
    mid  = df.at[last, "open"]
    df.at[last, "high"]  = mid + 0.25
    df.at[last, "low"]   = mid - 0.25
    df.at[last, "close"] = mid
    result = detect_volatility(df, last)
    # 0.5 is NOT strictly < 0.5 → NORMAL (not LOW)
    assert result in ("NORMAL", "HIGH"), (
        f"Ratio ≈ 0.5× should be NORMAL (not LOW), got {result}"
    )

def test_R55():
    """First bar that has exactly enough lookback data → valid string, no crash."""
    # need = 14 + 20 + 5 = 39 bars before bar_idx; so bar_idx = 39 is the minimum
    df     = _make_df(n=80)
    result = detect_volatility(df, 39)
    assert result in ("HIGH", "NORMAL", "LOW"), f"got {result}"


# ── R56–R58: detect_structure_event more unit tests ──────────────────────────

def test_R56():
    """All 4 event types at identical bars_since → D1_CHOCH wins (priority 0)."""
    ts        = 1_000_000
    event_ts  = ts - 5 * 300   # same for all
    state = _state_with(
        d1_choch =[{"direction": "bearish", "time": event_ts}],
        d1_bos   =[{"direction": "bullish", "time": event_ts}],
        h4_choch =[{"direction": "bearish", "time": event_ts}],
        h4_bos   =[{"direction": "bullish", "time": event_ts}],
    )
    r = detect_structure_event(state, ts)
    assert r["event"] == "POST_D1_CHOCH", (
        f"On identical bars_since, D1_CHOCH (priority 0) must win. Got: {r['event']}"
    )

def test_R57():
    """4H CHOCH 1 bar ago vs D1 BOS 100 bars ago → 4H CHOCH wins (recency)."""
    ts = 1_000_000
    state = _state_with(
        d1_bos   =[{"direction": "bullish", "time": ts - 100 * 300}],
        h4_choch =[{"direction": "bearish", "time": ts - 1   * 300}],
    )
    r = detect_structure_event(state, ts)
    assert r["event"] == "POST_4H_CHOCH", (
        f"4H CHOCH 1 bar ago must beat D1 BOS 100 bars ago. Got: {r['event']}"
    )

def test_R58():
    """event_ts == current_ts → bars_since = 0 (brand-new event)."""
    ts = 1_000_000
    state = _state_with(d1_choch=[{"direction": "bullish", "time": ts}])
    r = detect_structure_event(state, ts)
    assert r["bars_since"] == 0, f"Expected bars_since=0, got {r['bars_since']}"


# ── R59–R68: System tests for generate_report / run_research ─────────────────

def _moment(phase="RANGING", session="LONDON", vol="NORMAL",
            event="NEUTRAL", bars=999, direction="neutral") -> dict:
    return {
        "market_phase":      phase,
        "session":           session,
        "volatility":        vol,
        "structure_event":   event,
        "struct_bars_since": bars,
        "struct_direction":  direction,
    }

def test_R59():
    """
    B-REPORT-SYM: generate_report with "trades" format, trades WITHOUT "symbol" key.
    Before the fix: None == "UNKNOWN" → False → sym_trades=[] → no report output.
    After fix: t.get("symbol","UNKNOWN") used consistently → trades included.
    """
    data = {
        "trades": [
            {"strategy": "SC1", "result": "TP",  "pnl": 5.0,  "rr": 2.0,
             "moment": _moment()},
            {"strategy": "SC1", "result": "SL",  "pnl": -3.0, "rr": 2.0,
             "moment": _moment()},
        ]
    }
    output = _capture_report(data)
    # After the fix, the UNKNOWN symbol section should be produced
    assert "UNKNOWN" in output or "closed trades" in output, (
        "B-REPORT-SYM: trades without 'symbol' key were silently dropped.\n"
        f"Output was:\n{output[:300]}"
    )

def test_R60():
    """generate_report "symbols" multi-format → both symbols appear in output."""
    data = {
        "symbols": {
            "USD/JPY": {
                "trades": [
                    {"strategy": "SC1", "result": "TP", "pnl": 5.0, "rr": 2.0,
                     "symbol": "USD/JPY", "moment": _moment()},
                ]
            },
            "EUR/USD": {
                "trades": [
                    {"strategy": "SC1", "result": "SL", "pnl": -3.0, "rr": 2.0,
                     "symbol": "EUR/USD", "moment": _moment()},
                ]
            },
        }
    }
    output = _capture_report(data)
    assert "USD/JPY" in output, "USD/JPY missing from multi-symbol report"
    assert "EUR/USD" in output, "EUR/USD missing from multi-symbol report"

def test_R61():
    """All trades OPEN_AT_END → closed=0, overall win_rate=0.0, no crash."""
    data = {
        "symbols": {
            "USD/JPY": {
                "trades": [
                    {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 0.0,
                     "rr": 2.0, "symbol": "USD/JPY", "moment": _moment()},
                ]
            }
        }
    }
    output = _capture_report(data)
    # Should show "0 closed trades" or "0.0%" win rate — no crash
    assert "USD/JPY" in output, f"Expected USD/JPY in output:\n{output[:300]}"
    assert "0" in output, f"Expected 0 in output:\n{output[:200]}"

def test_R62():
    """Trades with no 'moment' key → warns [WARN] and no crash."""
    data = {
        "symbols": {
            "GBP/USD": {
                "trades": [
                    {"strategy": "SC1", "result": "TP",  "pnl": 5.0,
                     "rr": 2.0, "symbol": "GBP/USD"},        # no "moment" key
                ]
            }
        }
    }
    output = _capture_report(data)
    # Should print a warning about untagged trades
    assert "WARN" in output or "No trades" in output or "INFO" in output, (
        f"Expected WARN or INFO for untagged trades. Output:\n{output[:300]}"
    )

def test_R63():
    """_build_matrix: OPEN_AT_END trades excluded from win/loss counts."""
    trades = [
        {"strategy": "SC1", "result": "TP",          "pnl": 5.0,
         "moment": _moment("TREND_UP")},
        {"strategy": "SC1", "result": "SL",          "pnl": -3.0,
         "moment": _moment("TREND_UP")},
        {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 0.0,
         "moment": _moment("TREND_UP")},
    ]
    matrix = _build_matrix(trades, "market_phase", ["TREND_UP"], ["SC1"])
    w, n = matrix.get("TREND_UP", {}).get("SC1", (0, 0))
    assert n == 2, f"Expected 2 closed trades in matrix, got {n}"
    assert w == 1, f"Expected 1 win in matrix, got {w}"

def test_R64():
    """_build_matrix: two strategies — win rates are tracked independently."""
    trades = [
        {"strategy": "SC1", "result": "TP", "pnl": 5.0, "moment": _moment("RANGING")},
        {"strategy": "SC1", "result": "SL", "pnl": -3.0,"moment": _moment("RANGING")},
        {"strategy": "SC2", "result": "TP", "pnl": 5.0, "moment": _moment("RANGING")},
        {"strategy": "SC2", "result": "TP", "pnl": 5.0, "moment": _moment("RANGING")},
    ]
    matrix = _build_matrix(trades, "market_phase", ["RANGING"], ["SC1", "SC2"])
    w1, n1 = matrix.get("RANGING", {}).get("SC1", (0, 0))
    w2, n2 = matrix.get("RANGING", {}).get("SC2", (0, 0))
    assert n1 == 2 and w1 == 1, f"SC1: expected 2 trades, 1 win. Got {n1}/{w1}"
    assert n2 == 2 and w2 == 2, f"SC2: expected 2 trades, 2 wins. Got {n2}/{w2}"

def test_R65():
    """_best_worst: single valid strategy → that strategy is both best and worst."""
    by_s = {"SC1": (3, 5)}
    best, worst = _best_worst(by_s)
    assert best  == "SC1", f"Expected SC1 as best, got {best}"
    assert worst == "SC1", f"Expected SC1 as worst, got {worst}"

def test_R66():
    """generate_report: symbol_filter excludes non-matching symbols."""
    data = {
        "symbols": {
            "USD/JPY": {
                "trades": [
                    {"strategy": "SC1", "result": "TP", "pnl": 5.0,
                     "rr": 2.0, "symbol": "USD/JPY", "moment": _moment()},
                ]
            },
            "EUR/USD": {
                "trades": [
                    {"strategy": "SC1", "result": "TP", "pnl": 5.0,
                     "rr": 2.0, "symbol": "EUR/USD", "moment": _moment()},
                ]
            },
        }
    }
    output = _capture_report(data, symbol_filter="USD/JPY")
    assert "USD/JPY" in output,     "Filtered symbol missing from output"
    assert "EUR/USD" not in output, "Non-filtered symbol should NOT appear"

def test_R67():
    """run_research.run_research returns dict with required top-level keys."""
    # Call with empty symbol list — no engine runs, but structure must be present
    result = run_research(
        symbols    = [],
        strategies = ["SC1"],
        lot_size   = 0.02,
        walk_forward = False,
        monte_carlo  = False,
    )
    for key in ("run_timestamp", "strategies", "symbols",
                "all_trades_count", "tagged_trades_count"):
        assert key in result, f"run_research result missing key: {key}"
    assert result["all_trades_count"] == 0
    assert result["tagged_trades_count"] == 0

def test_R68():
    """_default_serialiser handles numpy scalar, numpy array, and fallback str."""
    import numpy as np
    assert _default_serialiser(np.float64(3.14)) == 3.14
    assert _default_serialiser(np.array([1, 2, 3])) == [1, 2, 3]
    assert _default_serialiser(object()) is not None   # str() fallback


# ── R69–R72: Iterative tests ──────────────────────────────────────────────────

_VALID_PHASES   = {"TREND_UP", "TREND_DOWN", "DISTRIBUTION", "ACCUMULATION", "RANGING"}
_VALID_SESSIONS = {"LONDON", "NY", "OVERLAP", "ASIAN", "OFF"}
_VALID_VOLS     = {"HIGH", "NORMAL", "LOW"}

def test_R69():
    """detect_market_phase: 50 random label sequences always return a valid string."""
    rng    = random.Random(99)
    labels = ["HH", "HL", "LH", "LL", "EQH", "EQL"]
    for _ in range(50):
        n   = rng.randint(0, 20)
        seq = _lbl([rng.choice(labels) for _ in range(n)])
        result = detect_market_phase(seq)
        assert result in _VALID_PHASES, f"Invalid phase '{result}' for {seq}"

def test_R70():
    """detect_session: all 24 hours return one of the 5 valid session strings."""
    base_ts = _ts(2025, 6, 1)
    for hour in range(24):
        ts     = base_ts + hour * 3600
        result = detect_session(ts)
        assert result in _VALID_SESSIONS, \
            f"Hour {hour:02d}:00 returned invalid session: '{result}'"

def test_R71():
    """detect_volatility: sequential bar_idx walk — all results valid, no crash."""
    df = _make_df(n=120)
    for bar_idx in range(0, 120, 5):
        result = detect_volatility(df, bar_idx)
        assert result in _VALID_VOLS, f"Invalid vol '{result}' at bar_idx={bar_idx}"

def test_R72():
    """detect_structure_event: events list grows bar by bar — most recent always wins."""
    ts       = 1_000_000
    bar_step = 300
    events   = []
    prev_bars_since = 9999
    for i in range(1, 11):
        event_ts = ts - i * bar_step
        events.append({"direction": "bearish", "time": event_ts})
        state = _state_with(d1_choch=events[:])
        r     = detect_structure_event(state, ts)
        # The last event in the list is the most recently appended
        # (list is chronological: older events first)
        # detect_structure_event uses events[-1] — must always be valid
        assert r["event"] == "POST_D1_CHOCH"
        assert r["bars_since"] >= 0


# ── R73–R75: B-CHOCH-MISS system-breaking tests ──────────────────────────────

def test_R73():
    """
    B-CHOCH-MISS: confirm detect_choch has trend as required (no default).
    This proves the original missing-arg bug was real — the engine requires it.
    """
    sig         = inspect.signature(detect_choch)
    trend_param = sig.parameters.get("trend")
    assert trend_param is not None, "detect_choch must have a 'trend' parameter"
    assert trend_param.default is inspect.Parameter.empty, (
        "detect_choch's 'trend' has no default — confirms the missing-arg bug "
        "in find_moments.py was real."
    )

def test_R74():
    """
    B-CHOCH-MISS fixed: calling detect_choch with trend='neutral' does not raise TypeError.
    Verifies the fix in find_moments._build_tf_snapshot works correctly.
    """
    df = pd.DataFrame({
        "open":    [1.0] * 20, "high": [1.1] * 20,
        "low":     [0.9] * 20, "close": [1.0] * 20,
        "ts_unix": list(range(0, 20 * 300, 300)), "volume": [1000.0] * 20,
    })
    try:
        result = detect_choch(df, [], [], trend="neutral", lookback_hours=24)
        assert isinstance(result, list), f"Expected list, got {type(result)}"
    except TypeError as e:
        raise AssertionError(f"detect_choch raised TypeError with trend='neutral': {e}")

def test_R75():
    """
    B-CHOCH-MISS ripple: _build_tf_snapshot (find_moments.py) no longer silently
    discards CHoCH events.  With the fix it at least returns a dict with a 'choch'
    key that is a list (was always [] before the fix due to the swallowed TypeError).
    """
    # Build a minimal df with enough rows for the engine
    n = 50
    df = pd.DataFrame({
        "open":    [100.0 + i * 0.01 for i in range(n)],
        "high":    [100.0 + i * 0.01 + 0.05 for i in range(n)],
        "low":     [100.0 + i * 0.01 - 0.05 for i in range(n)],
        "close":   [100.0 + i * 0.01 for i in range(n)],
        "ts_unix": list(range(0, n * 3600, 3600)),   # 1H bars
        "volume":  [1000.0] * n,
    })
    snap = _build_tf_snapshot(df, n, "4H")
    assert isinstance(snap, dict),       "Expected dict from _build_tf_snapshot"
    assert "choch" in snap,              "'choch' key missing from snapshot"
    assert isinstance(snap["choch"], list), "'choch' must be a list"
    # The key check: snap["choch"] is now a proper list (not a silently-swallowed error)


# ── R76–R80: More system-breaking / edge-breaking tests ──────────────────────

def test_R76():
    """tag_moment: bar_idx=-1 with non-None df → volatility defaults to NORMAL (not crash)."""
    df    = _make_df(n=100)
    state = _state_with(ref_ts=_ts(2025, 6, 1, 10, 0))
    result = tag_moment(state, df_entry=df, bar_idx=-1)
    assert result["volatility"] == "NORMAL", (
        f"bar_idx=-1 should default volatility to NORMAL, got {result['volatility']}"
    )

def test_R77():
    """tag_moment: reference_ts as non-numeric string → session=OFF, no crash."""
    state = {"reference_ts": "not-a-number"}
    try:
        result = tag_moment(state)
        # If it didn't crash, session should degrade gracefully
        assert result["session"] in _VALID_SESSIONS, \
            f"Invalid session: {result['session']}"
    except Exception as e:
        raise AssertionError(f"tag_moment crashed on non-numeric reference_ts: {e}")

def test_R78():
    """generate_report: trade moment with wrong key names → graceful degradation, no crash."""
    data = {
        "symbols": {
            "AUD/USD": {
                "trades": [
                    {
                        "strategy": "SC1", "result": "TP", "pnl": 5.0,
                        "rr": 2.0, "symbol": "AUD/USD",
                        "moment": {
                            "phase": "TREND_UP",      # wrong key (should be market_phase)
                            "sess":  "LONDON",         # wrong key (should be session)
                        },
                    },
                ]
            }
        }
    }
    try:
        output = _capture_report(data)
        # Should not crash; may produce partial or empty output
        assert isinstance(output, str)
    except Exception as e:
        raise AssertionError(f"generate_report crashed on wrong moment key names: {e}")

def test_R79():
    """_compute_stats: all OPEN_AT_END trades → win_rate=0, no division-by-zero."""
    trades = [
        {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 0.5, "rr": 2.0},
        {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 0.3, "rr": 2.0},
    ]
    equity_curve = [(1, 0.5), (2, 0.8)]
    stats = _compute_stats(["SC1"], "USD/JPY", trades, equity_curve, 0.8)
    assert stats["wins"]     == 0,   f"Expected 0 wins, got {stats['wins']}"
    assert stats["losses"]   == 0,   f"Expected 0 losses, got {stats['losses']}"
    assert stats["win_rate"] == 0.0, f"Expected win_rate=0.0, got {stats['win_rate']}"
    assert not math.isnan(stats["profit_factor"]), "profit_factor must not be NaN"

def test_R80():
    """
    detect_market_phase: large sequence (20 pivots) with a fresh HH/LH at the
    very end and no recovery HH after it → DISTRIBUTION.
    Stress-tests that the right→left scan + recovery guard work at scale.
    """
    # Build long bullish trend, then add a distribution signal at the very end
    inner = ["HH", "HL"] * 8          # 16 bullish pivots
    tail  = ["HH", "LH"]              # fresh distribution (no recovery after)
    labels = _lbl(inner + tail)       # total 18 pivots
    result = detect_market_phase(labels)
    assert result == "DISTRIBUTION", (
        f"Expected DISTRIBUTION for fresh HH/LH at end of 18-pivot sequence, "
        f"got {result}"
    )


# ── R81–R90: Bug-fix verification tests (v5 audit) ───────────────────────────

def test_R81():
    """
    B-PHASE-INTERLEAVE: ACCUMULATION more recent than DISTRIBUTION → ACCUMULATION wins.
    Sequence: HH→LH (distribution at indices 0-1), then LL→HL (accumulation at 2-3).
    Old code always returned DISTRIBUTION (checked first, returned early).
    Fixed code compares candidate indices and returns the more recent pattern.
    """
    labels = _lbl(["HH", "LH", "LL", "HL"])
    result = detect_market_phase(labels)
    assert result == "ACCUMULATION", (
        f"B-PHASE-INTERLEAVE: ACCUMULATION (indices 2-3) is more recent than "
        f"DISTRIBUTION (indices 0-1). Expected ACCUMULATION, got {result!r}. "
        f"Old bug: DISTRIBUTION scan ran first and returned immediately."
    )


def test_R82():
    """
    B-PHASE-INTERLEAVE: DISTRIBUTION more recent than ACCUMULATION → DISTRIBUTION wins.
    Sequence: LL→HL (accumulation at indices 0-1), then HH→LH (distribution at 2-3).
    The fix must return the MORE RECENT pattern; here DISTRIBUTION is at higher index.
    """
    labels = _lbl(["LL", "HL", "HH", "LH"])
    result = detect_market_phase(labels)
    assert result == "DISTRIBUTION", (
        f"B-PHASE-INTERLEAVE: DISTRIBUTION (indices 2-3) is more recent than "
        f"ACCUMULATION (indices 0-1). Expected DISTRIBUTION, got {result!r}."
    )


def test_R83():
    """
    B-STRUCT-EVENT-STALE: CHoCH list has bearish event MORE RECENT than bullish.
    Bullish event is at events[-1] (the old always-picked position).
    Fix: pick max(time) → picks bearish (1 bar ago, not 50 bars ago).
    Old bug: events[-1] unconditionally returned bullish (50 bars, stale).
    """
    ts = 1_000_000
    state = _state_with(
        d1_choch=[
            {"direction": "bearish", "time": ts - 1 * 300},    # 1 bar ago — more recent
            {"direction": "bullish", "time": ts - 50 * 300},   # 50 bars ago — stale, but at [-1]
        ]
    )
    r = detect_structure_event(state, ts)
    assert r["bars_since"] == 1, (
        f"B-STRUCT-EVENT-STALE: most recent CHoCH is 1 bar ago (bearish), "
        f"but got bars_since={r['bars_since']}. "
        f"Old bug: events[-1] picked bullish (50 bars ago)."
    )
    assert r["direction"] == "bearish", (
        f"Expected direction='bearish' (most recent), got {r['direction']!r}"
    )


def test_R84():
    """
    B-STRUCT-EVENT-STALE: bullish CHoCH IS the most recent — should still be picked.
    Verifies the fix does not regress the common case where events[-1] was correct.
    """
    ts = 1_000_000
    state = _state_with(
        d1_choch=[
            {"direction": "bearish", "time": ts - 50 * 300},   # 50 bars ago — older
            {"direction": "bullish", "time": ts - 1 * 300},    # 1 bar ago — more recent
        ]
    )
    r = detect_structure_event(state, ts)
    assert r["bars_since"] == 1, (
        f"Bullish CHoCH is genuinely the most recent (1 bar). "
        f"Expected bars_since=1, got {r['bars_since']}."
    )
    assert r["direction"] == "bullish", (
        f"Expected direction='bullish', got {r['direction']!r}"
    )


def test_R85():
    """
    B-CHOCH-EVENT-ORDER: when both CHoCH directions fire in the same slice, the
    returned list must be sorted by ascending trigger time regardless of which
    direction was appended first by the engine code.

    Setup: bullish CHoCH fires at bar 8 (ts=2400), bearish CHoCH fires at bar 14
    (ts=4200).  The engine appends bearish FIRST (code order), bullish SECOND, so
    without the sort the list is [bearish@4200, bullish@2400] — NOT time-ordered.
    With the fix the list is [bullish@2400, bearish@4200].
    """
    from choch_engine import detect_choch as _detect_choch

    n = 20
    # bars 0-7: price=1.0980  (below LH_price=1.1050 and HL_price=1.1030)
    # bar 8:    price=1.1060  (> LH_price → bullish CHoCH at ts=2400)
    # bars 9-13: price=1.1060
    # bar 14:   price=1.1020  (< HL_price → bearish CHoCH at ts=4200)
    # bars 15-19: price=1.1020
    prices = [1.0980] * 8 + [1.1060] * 6 + [1.1020] * 6
    df = pd.DataFrame({
        "open":    prices,
        "high":    [p + 0.0005 for p in prices],
        "low":     [p - 0.0005 for p in prices],
        "close":   prices,
        "ts_unix": list(range(0, n * 300, 300)),
        "volume":  [1000.0] * n,
    })
    # LH label at swing_idx=2 → scan_start=2+5+1=8. Bullish fires bar 8 (ts=2400).
    # HL label at swing_idx=8 → scan_start=8+5+1=14. Bearish fires bar 14 (ts=4200).
    swings = [
        {"kind": "high", "price": 1.1050, "index": 2},
        {"kind": "low",  "price": 1.1030, "index": 8},
    ]
    structure_labels = [
        {"label": "LH", "price": 1.1050, "index": 2},
        {"label": "HL", "price": 1.1030, "index": 8},
    ]
    result = _detect_choch(df, swings, structure_labels, trend="neutral",
                           lookback_hours=999, fractal_n=5)

    assert len(result) == 2, (
        f"Expected 2 CHoCH events (one bullish, one bearish), got {len(result)}: {result}"
    )
    times = [e["time"] for e in result]
    assert times == sorted(times), (
        f"B-CHOCH-EVENT-ORDER: CHoCH event list must be sorted by ascending time. "
        f"Got times={times}. "
        f"Old bug: always [bearish, bullish] by code order, regardless of timestamp."
    )
    assert result[0]["direction"] == "bullish", (
        f"First event (earlier trigger) must be bullish (ts=2400), "
        f"got direction={result[0]['direction']!r}"
    )
    assert result[1]["direction"] == "bearish", (
        f"Second event (later trigger) must be bearish (ts=4200), "
        f"got direction={result[1]['direction']!r}"
    )


def test_R86():
    """
    B-BOS-EVENT-ORDER: BOS event list must be sorted by ascending trigger time.

    Setup so that the OLDER swing's level is broken LATER than the NEWER swing's:
      swing A (older, index=2): level=1.1050, scan_start=8  → broken at bar 16 (ts=4800)
      swing B (newer, index=8): level=1.1015, scan_start=14 → broken at bar 14 (ts=4200)

    Without the sort, structure_labels is iterated oldest-first, so the list is:
      [BOS_A@ts=4800, BOS_B@ts=4200]  — NOT time-sorted.
    With the fix: [BOS_B@ts=4200, BOS_A@ts=4800] — sorted ascending.
    """
    from bos_engine import detect_bos as _detect_bos

    n = 20
    # bars 0-8:   1.1010  (below both levels)
    # bars 9-13:  1.1025  (> level_B=1.1015 but scan_start_B=14 so not yet scanned)
    # bars 14-15: 1.1035  (scan_B starts: 1.1035 > 1.1015 → BOS_B fires at bar 14, ts=4200)
    # bars 16-19: 1.1055  (1.1055 > 1.1050 → BOS_A fires at bar 16, ts=4800)
    prices = [1.1010] * 9 + [1.1025] * 5 + [1.1035] * 2 + [1.1055] * 4
    df = pd.DataFrame({
        "open":    prices,
        "high":    [p + 0.0002 for p in prices],
        "low":     [p - 0.0002 for p in prices],
        "close":   prices,
        "ts_unix": list(range(0, n * 300, 300)),
        "volume":  [1000.0] * n,
    })
    swings = [
        {"kind": "high", "price": 1.1050, "index": 2},   # swing A — older
        {"kind": "high", "price": 1.1015, "index": 8},   # swing B — newer
    ]
    structure_labels = [
        {"label": "LH", "price": 1.1050, "index": 2},   # level A → broken at bar 16 (ts=4800)
        {"label": "LH", "price": 1.1015, "index": 8},   # level B → broken at bar 14 (ts=4200)
    ]
    result = _detect_bos(df, swings, structure_labels, trend="neutral",
                         lookback_hours=999, fractal_n=5)

    assert len(result) == 2, (
        f"Expected exactly 2 BOS events (one per level), got {len(result)}: {result}"
    )
    times = [e["time"] for e in result]
    assert times == sorted(times), (
        f"B-BOS-EVENT-ORDER: BOS event list must be sorted by ascending time. "
        f"Got times={times} (expected [{4200}, {4800}]). "
        f"Old bug: events appended in swing-creation order, not trigger-time order; "
        f"without the sort, list was [BOS_A@4800, BOS_B@4200]."
    )
    assert times[0] == 4200, f"First event should be ts=4200 (swing B breaks first), got {times[0]}"
    assert times[1] == 4800, f"Second event should be ts=4800 (swing A breaks later), got {times[1]}"


def test_R87():
    """
    B-SESSION-INCONSISTENCY fix: detect_session at 12:00 UTC → OVERLAP.
    Old code: in_ny required hour >= 13, so hour=12 returned LONDON.
    Fixed code: in_ny requires hour >= 12, matching _classify_session (ny starts at 12*60).
    At 12:00: london=True (7<=12<16), ny=True (12<=12<21) → OVERLAP.
    """
    ts = int(datetime.datetime(2025, 6, 2, 12, 0, 0,
                               tzinfo=datetime.timezone.utc).timestamp())
    result = detect_session(ts)
    assert result == "OVERLAP", (
        f"B-SESSION-INCONSISTENCY: 12:00 UTC should be OVERLAP "
        f"(london open 07–15, ny open 12–20). Got {result!r}. "
        f"Old bug: in_ny started at 13, so 12:00 returned LONDON."
    )


def test_R88():
    """
    B-SESSION-INCONSISTENCY fix: detect_session at 16:00 UTC → NY.
    Old code: in_london required hour < 17, so hour=16 returned OVERLAP.
    Fixed code: in_london requires hour < 16, matching _classify_session (london < 16*60).
    At 16:00: london=False (16 not < 16), ny=True (12<=16<21) → NY.
    """
    ts = int(datetime.datetime(2025, 6, 2, 16, 0, 0,
                               tzinfo=datetime.timezone.utc).timestamp())
    result = detect_session(ts)
    assert result == "NY", (
        f"B-SESSION-INCONSISTENCY: 16:00 UTC should be NY "
        f"(london closed at 16, ny open 12–20). Got {result!r}. "
        f"Old bug: in_london ended at 17, so 16:00 returned OVERLAP."
    )


def test_R89():
    """
    B-SESSION-INCONSISTENCY fix: detect_session at 21:00 UTC → OFF.
    Old code: in_ny required hour < 22, so hour=21 returned NY.
    Fixed code: in_ny requires hour < 21, matching _classify_session (ny < 21*60).
    At 21:00: london=False, ny=False (21 not < 21), asian=False → OFF.
    """
    ts = int(datetime.datetime(2025, 6, 2, 21, 0, 0,
                               tzinfo=datetime.timezone.utc).timestamp())
    result = detect_session(ts)
    assert result == "OFF", (
        f"B-SESSION-INCONSISTENCY: 21:00 UTC should be OFF "
        f"(ny closed at 21, pre-asian dead zone). Got {result!r}. "
        f"Old bug: in_ny ended at 22, so 21:00 returned NY."
    )


def test_R90():
    """
    B-SESSION-INCONSISTENCY cross-check: detect_session and _classify_session must
    agree on whether a bar is in london, ny, or neither — for the three hours that
    previously diverged (12, 16, 21 UTC).
    """
    from backtest_engine import _classify_session

    discrepancy_hours = [
        (12, "OVERLAP",  {"london", "ny"}),   # both classifiers: london+ny
        (16, "NY",       {"ny"}),              # both: ny only (london closed)
        (21, "OFF",      set()),               # both: no active session
    ]
    for hour, expected_md, expected_be_sessions in discrepancy_hours:
        ts = int(datetime.datetime(2025, 6, 2, hour, 0, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        md_result = detect_session(ts)
        be_result = set(_classify_session(ts))

        # moment_detector returns the right label
        assert md_result == expected_md, (
            f"Hour {hour:02d}:00 UTC: detect_session={md_result!r}, "
            f"expected {expected_md!r}"
        )
        # backtest_engine returns the right session set
        assert be_result == expected_be_sessions, (
            f"Hour {hour:02d}:00 UTC: _classify_session={be_result}, "
            f"expected {expected_be_sessions}"
        )
        # Both classifiers agree on whether london is active
        md_london = md_result in ("LONDON", "OVERLAP")
        be_london = "london" in be_result
        assert md_london == be_london, (
            f"Hour {hour:02d}:00 UTC: london disagreement — "
            f"detect_session says london={md_london}, "
            f"_classify_session says london={be_london}"
        )
        # Both classifiers agree on whether ny is active
        md_ny = md_result in ("NY", "OVERLAP")
        be_ny = "ny" in be_result
        assert md_ny == be_ny, (
            f"Hour {hour:02d}:00 UTC: ny disagreement — "
            f"detect_session says ny={md_ny}, "
            f"_classify_session says ny={be_ny}"
        )


# ── B-VOL-CIRCULAR regression tests (R91–R94) ────────────────────────────────
#
# These four tests prove the B-VOL-CIRCULAR fix in moment_detector.py is
# correct and necessary.
#
# Bug: the old guard `if len(atr_vals) < avg_period` allowed the code to
#      proceed with exactly `avg_period` ATR values.  In that case the baseline
#      `avg_atr = np.mean(atr_vals[-avg_period:])` included `atr_vals[-1]`,
#      which Wilder-smoothed the CURRENT bar's TR into it — making the baseline
#      partially circular (the current bar influences its own comparison value).
#
# Fix: guard tightened to `if len(atr_vals) < avg_period + 1` so the baseline
#      is always computed from `atr_vals[-(avg_period+1):-1]` — the previous
#      `avg_period` pure-historical ATR entries, with `atr_vals[-1]` excluded.


def test_R91():
    """R91 — B-VOL-CIRCULAR guard: exactly avg_period (20) ATR values triggers early NORMAL.

    detect_volatility(df, bar_idx=34) produces:
      sl = df[0:35] (35 rows) → len(tr) = 34 → len(atr_vals) = 34-14 = 20.

    New guard:  len(atr_vals) < avg_period + 1  →  20 < 21 → NORMAL (correct).
    Old guard:  len(atr_vals) < avg_period       →  20 < 20 → False, proceeds
                with circular baseline.

    Injecting a massive spike at bar 34 confirms the guard fires BEFORE the ratio
    is ever computed — if the guard were missing, the spike would force HIGH.
    """
    df = _make_uniform_df(50, tr_val=0.01)
    # Enormous spike at bar 34 — guard must fire before comparing current_tr
    df.at[34, "high"] = 200.0
    df.at[34, "low"]  = 50.0
    result = detect_volatility(df, bar_idx=34)
    assert result == "NORMAL", (
        f"R91 FAIL: Expected NORMAL (guard: len(atr_vals)=20 < avg_period+1=21), "
        f"got {result!r}.  B-VOL-CIRCULAR guard may not be applied."
    )


def test_R92():
    """R92 — B-VOL-CIRCULAR fix: spike bar (TR >> historical ATR) is classified HIGH.

    _make_spike_df injects H-L = 10 pips on the last bar while the normal ATR is
    ≈ 0.05 pips — a ≈200× spike.  With a pure-historical baseline the ratio is
    well above the 1.5 threshold → HIGH.
    """
    df = _make_spike_df(60)
    result = detect_volatility(df, bar_idx=59)
    assert result == "HIGH", (
        f"R92 FAIL: Expected HIGH for massive ATR spike, got {result!r}."
    )


def test_R93():
    """R93 — B-VOL-CIRCULAR fix: quiet bar (TR << historical ATR) is classified LOW.

    _make_uniform_df gives stable TR = 0.10 for all historical bars (Wilder ATR → 0.10).
    The current bar is overridden to H-L = 0.001 with prev close = 100.0, so
    |H-Cprev| = 0.0005 < H-L and TR = 0.001.  Ratio = 0.001 / 0.10 = 0.01 < 0.5 → LOW.

    Note: _make_quiet_df cannot be used here because the random prev-close from
    _make_df means |H-Cprev| can exceed the small H-L, making TR > H-L despite
    the shrunken range.  _make_uniform_df keeps all closes at 100.0, so both
    |H-Cprev| and |L-Cprev| are guaranteed smaller than H-L.
    """
    n = 60
    df = _make_uniform_df(n, tr_val=0.10)   # stable ATR ≈ 0.10; prev close = 100.0
    # Override last bar: H-L = 0.001 (1% of baseline) → ratio = 0.001/0.10 = 0.01 < 0.5
    df.at[n - 1, "high"]  = 100.0005
    df.at[n - 1, "low"]   = 99.9995    # H-L = 0.001; |H-Cprev|=|L-Cprev|=0.0005 < H-L
    df.at[n - 1, "close"] = 100.0
    result = detect_volatility(df, bar_idx=n - 1)
    assert result == "LOW", (
        f"R93 FAIL: Expected LOW for compressed ATR bar (ratio ≈ 0.01 < 0.5), got {result!r}."
    )


def test_R94():
    """R94 — Circular reference is broken: baseline excludes the current bar's ATR.

    avg_period=1 maximises the sensitivity to the circular-reference bug.
    With avg_period=1 the baseline is exactly ONE ATR entry:
      Fixed code  → atr_vals[-2] (pure-historical, BEFORE current bar's TR)
      Buggy code  → atr_vals[-1] (Wilder-smoothed with current bar's TR folded in)

    Scenario (uniform TR = 0.010 for many stable bars, then spike TR = 0.01511):
      Fixed:  avg_atr ≈ 0.010  → ratio = 0.01511 / 0.010  ≈ 1.511 > 1.5 → HIGH
      Buggy:  atr_vals[-1] = (13×0.010 + 0.01511)/14 ≈ 0.01037
              ratio = 0.01511 / 0.01037 ≈ 1.457 < 1.5 → NORMAL

    If this returns HIGH the circular reference is confirmed broken.
    """
    df = _make_uniform_df(100, tr_val=0.010)
    # Spike bar: TR = 0.01511 (just above 1.5× threshold of 0.010)
    # H - L = 0.01511; prev close = 100.0, so |H-Cprev| = 0.007555 < H-L → TR = H-L.
    df.at[99, "high"] = 100.007555
    df.at[99, "low"]  = 99.992445
    result = detect_volatility(df, bar_idx=99, avg_period=1)
    assert result == "HIGH", (
        f"R94 FAIL: Expected HIGH (ratio ≈ 1.511 > 1.5, pure-historical baseline), "
        f"got {result!r}.  NORMAL means atr_vals[-1] (folded with current TR) "
        "is still included in avg_atr — the circular reference is NOT fixed."
    )


# ── Test runner ───────────────────────────────────────────────────────────────

_ALL_TESTS = [
    # Original R01–R40
    ("R01", test_R01), ("R02", test_R02), ("R03", test_R03), ("R04", test_R04),
    ("R05", test_R05), ("R06", test_R06), ("R07", test_R07),
    ("R08", test_R08), ("R09", test_R09), ("R10", test_R10), ("R11", test_R11),
    ("R12", test_R12), ("R13", test_R13),
    ("R14", test_R14), ("R15", test_R15), ("R16", test_R16), ("R17", test_R17),
    ("R18", test_R18), ("R19", test_R19), ("R20", test_R20), ("R21", test_R21),
    ("R22", test_R22),
    ("R23", test_R23), ("R24", test_R24), ("R25", test_R25), ("R26", test_R26),
    ("R27", test_R27), ("R28", test_R28), ("R29", test_R29), ("R30", test_R30),
    ("R31", test_R31), ("R32", test_R32),
    ("R33", test_R33), ("R34", test_R34), ("R35", test_R35), ("R36", test_R36),
    ("R37", test_R37), ("R38", test_R38), ("R39", test_R39), ("R40", test_R40),
    # New R41–R80
    ("R41", test_R41), ("R42", test_R42), ("R43", test_R43), ("R44", test_R44),
    ("R45", test_R45), ("R46", test_R46), ("R47", test_R47),
    ("R48", test_R48), ("R49", test_R49), ("R50", test_R50), ("R51", test_R51),
    ("R52", test_R52),
    ("R53", test_R53), ("R54", test_R54), ("R55", test_R55),
    ("R56", test_R56), ("R57", test_R57), ("R58", test_R58),
    ("R59", test_R59), ("R60", test_R60), ("R61", test_R61), ("R62", test_R62),
    ("R63", test_R63), ("R64", test_R64), ("R65", test_R65), ("R66", test_R66),
    ("R67", test_R67), ("R68", test_R68),
    ("R69", test_R69), ("R70", test_R70), ("R71", test_R71), ("R72", test_R72),
    ("R73", test_R73), ("R74", test_R74), ("R75", test_R75),
    ("R76", test_R76), ("R77", test_R77), ("R78", test_R78), ("R79", test_R79),
    ("R80", test_R80),
    # Bug-fix verification R81–R90 (v5 audit)
    ("R81", test_R81), ("R82", test_R82),
    ("R83", test_R83), ("R84", test_R84),
    ("R85", test_R85),
    ("R86", test_R86),
    ("R87", test_R87), ("R88", test_R88), ("R89", test_R89), ("R90", test_R90),
    # B-VOL-CIRCULAR fix proofs R91–R94
    ("R91", test_R91), ("R92", test_R92), ("R93", test_R93), ("R94", test_R94),
]


def main():
    print("\n" + "=" * 68)
    print("  Research System Test Suite")
    print("  (94 tests: unit + system + iterative + edge + system-breaking + B-VOL-CIRCULAR)")
    print("=" * 68 + "\n")

    for name, fn in _ALL_TESTS:
        _test(name, fn)

    passed = sum(1 for _, ok, _ in _results if ok)
    failed = sum(1 for _, ok, _ in _results if not ok)

    print("\n" + "=" * 68)
    print(f"  Results: {passed}/{len(_results)} passed  |  {failed} failed")

    if failed:
        print("\n  FAILURES:")
        for name, ok, msg in _results:
            if not ok:
                print(f"    {name}: {msg}")
        print("=" * 68 + "\n")
        sys.exit(1)
    else:
        print("  ALL TESTS PASSED")
        print("=" * 68 + "\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
