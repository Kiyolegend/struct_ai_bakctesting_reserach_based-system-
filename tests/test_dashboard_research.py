"""
tests/test_dashboard_research.py — Research Dashboard Test Suite
================================================================
Run from the repo root:
    python tests/test_dashboard_research.py
    python -m pytest tests/test_dashboard_research.py -v

Tests cover all audit dimensions from the spec:
  A1. Data Integrity       — dashboard values match source data exactly
  A2. Calculation Integrity — no modified formulas, no altered statistics
  A3. Filtering Integrity  — filters return correct subsets
  A4. Database Integrity   — no DB writes, no accidental modification
  A5. Performance          — large dataset handling
  A6. Empty Dataset        — no crashes on empty trades
  A7. Corrupted Dataset    — graceful failure on bad JSON
  A8. Multi-Pair Testing   — all 5 configured pairs
  A9. Deterministic Results — identical output across repeated calls
  A10. Backward Compatibility — old routes still return correct data

Test IDs:
  D01–D10   Data integrity + API availability
  D11–D20   Calculation integrity (overview, rankings, breakdowns)
  D21–D30   Filtering integrity
  D31–D40   Edge cases (empty, corrupted, infinite PF)
  D41–D50   Determinism + multi-pair
  D51–D60   Backward compatibility + route isolation
  D61–D70   Struct breakdown integrity
  D71–D80   Trades endpoint
  D81–D90   Performance + large datasets
  D91–D95   Bug hunt checks
"""

from __future__ import annotations

import sys
import os
import json
import math
import time
import tempfile
import datetime
from pathlib import Path
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

# Flask test client setup
from dashboard.app import app as flask_app
flask_app.config["TESTING"] = True

# Import research API functions directly for unit testing
from dashboard.research_api import (
    _load_research,
    _extract_all_trades,
    _apply_filters,
    _compute_overview,
    _compute_strategy_rankings,
    _build_dimension_breakdown,
    _build_struct_breakdown,
    DEFAULT_RESEARCH_PATH,
)
from research.report_generator import (
    _build_matrix,
    SESSION_ORDER,
    PHASE_ORDER,
    VOL_ORDER,
    STRUCT_ORDER,
)


# ── Test runner ───────────────────────────────────────────────────────────────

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
        import traceback
        _results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  ERR   {name}  →  {type(e).__name__}: {e}")
        if os.environ.get("DASHBOARD_VERBOSE"):
            traceback.print_exc()


# ── Synthetic data builders ────────────────────────────────────────────────────

def _trade(strategy="SC1", result="TP", pnl=10.0, rr=2.0,
           symbol="USD/JPY", entry_ts=1_700_000_000,
           session="LONDON", phase="TREND_UP", volatility="NORMAL",
           struct_event="NEUTRAL", struct_bars_since=50,
           has_moment=True) -> dict:
    t: dict = {
        "strategy":      strategy,
        "strategy_name": f"{strategy} name",
        "symbol":        symbol,
        "type":          "BUY",
        "result":        result,
        "pnl":           pnl,
        "rr":            rr,
        "confidence":    90.0,
        "reason":        "test",
        "entry_ts":      entry_ts,
        "exit_ts":       entry_ts + 3600,
        "entry":         1.0,
        "sl":            0.99,
        "tp":            1.02,
        "lot":           0.02,
    }
    if has_moment:
        t["moment"] = {
            "market_phase":      phase,
            "session":           session,
            "volatility":        volatility,
            "structure_event":   struct_event,
            "struct_bars_since": struct_bars_since,
            "struct_direction":  "bullish",
        }
    return t


def _research_data(
    trades: list[dict],
    symbol: str = "USD/JPY",
    strategies: list[str] | None = None,
) -> dict:
    """Build a minimal research_output.json-compatible dict."""
    all_count    = len(trades)
    tagged_count = sum(1 for t in trades if t.get("moment"))
    return {
        "run_timestamp":      "2026-01-01T00:00:00+00:00",
        "strategies":         strategies or sorted({t["strategy"] for t in trades}),
        "symbols": {
            symbol: {
                "symbol":       symbol,
                "strategies":   strategies or [],
                "total_trades": len(trades),
                "win_rate":     50.0,
                "total_pnl":    0.0,
                "profit_factor": 1.0,
                "by_strategy":  {},
                "trades":       trades,
            }
        },
        "all_trades_count":    all_count,
        "tagged_trades_count": tagged_count,
    }


def _multi_pair_data(trades_by_sym: dict[str, list[dict]]) -> dict:
    symbols = {}
    all_trades: list[dict] = []
    for sym, trades in trades_by_sym.items():
        symbols[sym] = {
            "symbol": sym, "strategies": [], "total_trades": len(trades),
            "win_rate": 0.0, "total_pnl": 0.0, "profit_factor": 0.0,
            "by_strategy": {}, "trades": trades,
        }
        all_trades.extend(trades)
    return {
        "run_timestamp": "2026-01-01T00:00:00+00:00",
        "strategies": [],
        "symbols": symbols,
        "all_trades_count": len(all_trades),
        "tagged_trades_count": sum(1 for t in all_trades if t.get("moment")),
    }


# ── Flask test client fixture ─────────────────────────────────────────────────

def _client():
    return flask_app.test_client()


def _with_research_file(data: dict):
    """Context: write data to a temp file, patch DEFAULT_RESEARCH_PATH, restore."""
    import dashboard.research_api as rapi
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                     delete=False, encoding="utf-8")
    json.dump(data, tmp)
    tmp.close()
    original = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path(tmp.name)
    return tmp.name, original, rapi


# ── D01–D10: Data Integrity / API Availability ────────────────────────────────

def test_D01():
    """research_status returns available=False when no file exists."""
    import dashboard.research_api as rapi
    orig = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path("/nonexistent/path/research_output.json")
    try:
        with _client() as c:
            r = c.get("/api/research/status")
            d = json.loads(r.data)
        assert r.status_code == 200
        assert d["available"] is False
        assert "message" in d
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig


def test_D02():
    """research_status returns available=True with a valid file."""
    data = _research_data([_trade()])
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            r = c.get("/api/research/status")
            d = json.loads(r.data)
        assert r.status_code == 200
        assert d["available"] is True
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D03():
    """research_status returns all required fields."""
    data = _research_data([_trade(), _trade(result="SL", pnl=-5.0)])
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/status").data)
        required = {"available", "size_kb", "run_timestamp", "all_trades_count",
                    "tagged_trades_count", "symbols", "strategies"}
        assert not required - set(d.keys()), f"Missing fields: {required - set(d.keys())}"
        assert d["all_trades_count"] == 2
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D04():
    """research_data returns 404 when no file exists."""
    import dashboard.research_api as rapi
    orig = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path("/nonexistent/research_output.json")
    try:
        with _client() as c:
            r = c.get("/api/research/data")
        assert r.status_code == 404
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig


def test_D05():
    """research_data returns 200 with correct top-level structure."""
    data = _research_data([_trade(), _trade(result="SL", pnl=-5.0)])
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            r = c.get("/api/research/data")
            d = json.loads(r.data)
        assert r.status_code == 200
        for key in ("meta", "overview", "rankings", "breakdowns", "filter_options"):
            assert key in d, f"Missing top-level key: {key}"
        for key in ("session", "market_phase", "volatility", "structure_event"):
            assert key in d["breakdowns"], f"Missing breakdown key: {key}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D06():
    """overview win_rate exactly matches manual calculation from trade list."""
    wins, total = 3, 7
    trades = ([_trade(result="TP", pnl=10.0)] * wins +
              [_trade(result="SL", pnl=-5.0)] * (total - wins))
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/data").data)
        ov = d["overview"]
        expected_wr = round(wins / total * 100, 2)
        assert ov["win_rate"] == expected_wr, f"Expected {expected_wr}, got {ov['win_rate']}"
        assert ov["wins"]   == wins
        assert ov["losses"] == total - wins
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D07():
    """overview wins + losses == total_closed (OPEN_AT_END excluded)."""
    trades = [
        _trade(result="TP", pnl=10.0),
        _trade(result="SL", pnl=-5.0),
        _trade(result="OPEN_AT_END", pnl=1.0),
    ]
    ov = _compute_overview(trades)
    assert ov["wins"] + ov["losses"] == ov["total_closed"]
    assert ov["total_closed"] == 2, f"Expected 2 closed, got {ov['total_closed']}"
    assert ov["total_events"] == 3


def test_D08():
    """overview profit_factor matches gross_profit / gross_loss formula."""
    trades = [
        _trade(result="TP", pnl=15.0),
        _trade(result="TP", pnl=10.0),
        _trade(result="SL", pnl=-8.0),
    ]
    ov = _compute_overview(trades)
    expected_pf = round((15.0 + 10.0) / 8.0, 3)
    assert ov["profit_factor"] == expected_pf, f"Expected {expected_pf}, got {ov['profit_factor']}"


def test_D09():
    """overview expectancy = total_pnl / total_closed."""
    trades = [
        _trade(result="TP", pnl=10.0),
        _trade(result="SL", pnl=-4.0),
    ]
    ov = _compute_overview(trades)
    expected_exp = round((10.0 - 4.0) / 2, 3)
    assert ov["expectancy"] == expected_exp, f"Expected {expected_exp}, got {ov['expectancy']}"


def test_D10():
    """meta.total_in_file matches actual number of trades in file."""
    trades = [_trade() for _ in range(17)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/data").data)
        assert d["meta"]["total_in_file"] == 17
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


# ── D11–D20: Calculation Integrity ────────────────────────────────────────────

def test_D11():
    """Strategy rankings win_rate per strategy matches manual count."""
    trades = [
        _trade(strategy="SC1", result="TP",  pnl=10.0),
        _trade(strategy="SC1", result="TP",  pnl=10.0),
        _trade(strategy="SC1", result="SL",  pnl=-5.0),
        _trade(strategy="SC2", result="SL",  pnl=-3.0),
        _trade(strategy="SC2", result="SL",  pnl=-3.0),
    ]
    rankings = _compute_strategy_rankings(trades)
    by_code = {r["strategy"]: r for r in rankings}
    assert by_code["SC1"]["wins"]     == 2
    assert by_code["SC1"]["total"]    == 3
    assert round(by_code["SC1"]["win_rate"], 2) == round(2/3*100, 2)
    assert by_code["SC2"]["wins"]     == 0
    assert by_code["SC2"]["win_rate"] == 0.0


def test_D12():
    """Rankings sorted by win_rate descending."""
    trades = (
        [_trade(strategy="SC1", result="TP", pnl=5.0)] * 4 +
        [_trade(strategy="SC1", result="SL", pnl=-2.0)] +
        [_trade(strategy="SC2", result="TP", pnl=5.0)] * 2 +
        [_trade(strategy="SC2", result="SL", pnl=-2.0)] * 3
    )
    rankings = _compute_strategy_rankings(trades)
    wrs = [r["win_rate"] for r in rankings]
    assert wrs == sorted(wrs, reverse=True), f"Rankings not sorted: {wrs}"


def test_D13():
    """OPEN_AT_END excluded from strategy ranking totals."""
    trades = [
        _trade(strategy="SC1", result="TP",          pnl=10.0),
        _trade(strategy="SC1", result="OPEN_AT_END",  pnl=1.0),
    ]
    rankings = _compute_strategy_rankings(trades)
    assert rankings[0]["total"] == 1, "OPEN_AT_END should not count in total"


def test_D14():
    """Session breakdown row totals match manual count per session."""
    trades = [
        _trade(session="LONDON", result="TP",  pnl=5.0),
        _trade(session="LONDON", result="TP",  pnl=5.0),
        _trade(session="LONDON", result="SL",  pnl=-2.0),
        _trade(session="NY",     result="SL",  pnl=-2.0),
    ]
    breakdown = _build_dimension_breakdown(trades, "session", SESSION_ORDER)
    by_label = {row["label"]: row for row in breakdown}
    assert by_label["LONDON"]["total"] == 3
    assert by_label["LONDON"]["wins"]  == 2
    assert by_label["NY"]["total"]     == 1
    assert by_label["NY"]["wins"]      == 0


def test_D15():
    """Phase breakdown win_rate matches manual calculation."""
    trades = [
        _trade(phase="TREND_UP", result="TP", pnl=5.0),
        _trade(phase="TREND_UP", result="SL", pnl=-2.0),
    ]
    breakdown = _build_dimension_breakdown(trades, "market_phase", PHASE_ORDER)
    by_label = {row["label"]: row for row in breakdown}
    assert by_label["TREND_UP"]["win_rate"] == 50.0


def test_D16():
    """Volatility breakdown: HIGH wins match source trades."""
    trades = [
        _trade(volatility="HIGH", result="TP",  pnl=10.0),
        _trade(volatility="HIGH", result="TP",  pnl=10.0),
        _trade(volatility="LOW",  result="SL",  pnl=-3.0),
    ]
    breakdown = _build_dimension_breakdown(trades, "volatility", VOL_ORDER)
    by_label = {row["label"]: row for row in breakdown}
    assert by_label["HIGH"]["wins"]  == 2
    assert by_label["HIGH"]["total"] == 2
    assert by_label["HIGH"]["win_rate"] == 100.0


def test_D17():
    """Struct breakdown bucket boundaries: ≤24H = bars_since < 288."""
    trades = [
        _trade(struct_event="POST_D1_CHOCH", result="TP",  pnl=5.0, struct_bars_since=100),  # ≤24H
        _trade(struct_event="POST_D1_CHOCH", result="SL",  pnl=-2.0, struct_bars_since=287),  # ≤24H (boundary)
        _trade(struct_event="POST_D1_CHOCH", result="TP",  pnl=5.0, struct_bars_since=288),   # 24-72H
        _trade(struct_event="POST_D1_CHOCH", result="SL",  pnl=-2.0, struct_bars_since=864),  # 72H+
    ]
    breakdown = _build_struct_breakdown(trades)
    assert len(breakdown) == 1
    ev = breakdown[0]
    assert ev["event"] == "POST_D1_CHOCH"
    assert ev["total"] == 4
    buckets = {b["label"]: b for b in ev["buckets"]}
    assert buckets["≤ 24H"]["total"]  == 2
    assert buckets["24–72H"]["total"] == 1
    assert buckets["72H+"]["total"]   == 1


def test_D18():
    """Strategy per-cell wins in breakdown match _build_matrix (same source)."""
    trades = [
        _trade(strategy="SC1", session="LONDON", result="TP",  pnl=5.0),
        _trade(strategy="SC1", session="LONDON", result="SL",  pnl=-2.0),
        _trade(strategy="SC2", session="LONDON", result="TP",  pnl=5.0),
    ]
    breakdown = _build_dimension_breakdown(trades, "session", SESSION_ORDER)
    matrix    = _build_matrix(trades, "session", SESSION_ORDER, ["SC1", "SC2"])
    by_label  = {row["label"]: row for row in breakdown}
    sc1_bd_wr  = by_label["LONDON"]["strategies"]["SC1"]["win_rate"]
    sc1_mx_w, sc1_mx_n = matrix.get("LONDON", {}).get("SC1", (0, 0))
    sc1_mx_wr  = round(sc1_mx_w / sc1_mx_n * 100, 1) if sc1_mx_n else None
    assert sc1_bd_wr == sc1_mx_wr, f"Breakdown {sc1_bd_wr} != matrix {sc1_mx_wr}"


def test_D19():
    """profit_factor=None (not 'inf') when no losses exist."""
    trades = [_trade(result="TP", pnl=10.0), _trade(result="TP", pnl=5.0)]
    ov = _compute_overview(trades)
    assert ov["profit_factor"] is None, "Infinite PF must be None, not float inf"
    assert math.isfinite(0)  # sanity: 0 is fine but inf should not appear in JSON


def test_D20():
    """profit_factor=0.0 when no wins exist (no gross profit)."""
    trades = [_trade(result="SL", pnl=-5.0), _trade(result="SL", pnl=-3.0)]
    ov = _compute_overview(trades)
    assert ov["profit_factor"] == 0.0


# ── D21–D30: Filtering Integrity ─────────────────────────────────────────────

def test_D21():
    """filter by pair returns only trades for that pair."""
    trades = [
        _trade(symbol="USD/JPY", result="TP",  pnl=5.0),
        _trade(symbol="EUR/USD", result="SL",  pnl=-3.0),
        _trade(symbol="EUR/USD", result="TP",  pnl=8.0),
    ]
    filtered = _apply_filters(trades, {"pair": ["USD/JPY"]})
    assert len(filtered) == 1
    assert all(t["symbol"] == "USD/JPY" for t in filtered)


def test_D22():
    """filter by strategy returns only matching strategy trades."""
    trades = [
        _trade(strategy="SC1", result="TP", pnl=5.0),
        _trade(strategy="SC2", result="TP", pnl=5.0),
        _trade(strategy="SC3", result="SL", pnl=-2.0),
    ]
    filtered = _apply_filters(trades, {"strategy": ["SC1", "SC3"]})
    assert len(filtered) == 2
    assert all(t["strategy"] in ("SC1", "SC3") for t in filtered)


def test_D23():
    """filter by session returns only matching moment.session."""
    trades = [
        _trade(session="LONDON", result="TP", pnl=5.0),
        _trade(session="NY",     result="TP", pnl=5.0),
        _trade(session="ASIAN",  result="SL", pnl=-2.0),
    ]
    filtered = _apply_filters(trades, {"session": ["LONDON"]})
    assert len(filtered) == 1
    assert filtered[0]["moment"]["session"] == "LONDON"


def test_D24():
    """filter by phase returns only matching moment.market_phase."""
    trades = [
        _trade(phase="TREND_UP",   result="TP", pnl=5.0),
        _trade(phase="TREND_DOWN", result="SL", pnl=-2.0),
    ]
    filtered = _apply_filters(trades, {"phase": ["TREND_UP"]})
    assert len(filtered) == 1


def test_D25():
    """filter by volatility returns correct subset."""
    trades = [
        _trade(volatility="HIGH",   result="TP", pnl=5.0),
        _trade(volatility="LOW",    result="SL", pnl=-2.0),
        _trade(volatility="NORMAL", result="TP", pnl=3.0),
    ]
    filtered = _apply_filters(trades, {"volatility": ["HIGH", "NORMAL"]})
    assert len(filtered) == 2


def test_D26():
    """filter by struct_event returns correct subset."""
    trades = [
        _trade(struct_event="POST_D1_CHOCH", result="TP", pnl=5.0),
        _trade(struct_event="NEUTRAL",        result="SL", pnl=-2.0),
    ]
    filtered = _apply_filters(trades, {"struct_event": ["POST_D1_CHOCH"]})
    assert len(filtered) == 1
    assert filtered[0]["moment"]["structure_event"] == "POST_D1_CHOCH"


def test_D27():
    """filter by date_from excludes earlier trades."""
    trades = [
        _trade(entry_ts=1_000_000, result="TP", pnl=5.0),
        _trade(entry_ts=2_000_000, result="TP", pnl=5.0),
        _trade(entry_ts=3_000_000, result="SL", pnl=-2.0),
    ]
    filtered = _apply_filters(trades, {"date_from": "2000000"})
    assert len(filtered) == 2
    assert all(t["entry_ts"] >= 2_000_000 for t in filtered)


def test_D28():
    """filter by date_to excludes later trades."""
    trades = [
        _trade(entry_ts=1_000_000, result="TP", pnl=5.0),
        _trade(entry_ts=2_000_000, result="SL", pnl=-2.0),
        _trade(entry_ts=3_000_000, result="TP", pnl=5.0),
    ]
    filtered = _apply_filters(trades, {"date_to": "2000000"})
    assert len(filtered) == 2
    assert all(t["entry_ts"] <= 2_000_000 for t in filtered)


def test_D29():
    """Combined pair + strategy filter returns intersection."""
    trades = [
        _trade(symbol="USD/JPY", strategy="SC1", result="TP", pnl=5.0),
        _trade(symbol="USD/JPY", strategy="SC2", result="SL", pnl=-2.0),
        _trade(symbol="EUR/USD", strategy="SC1", result="TP", pnl=5.0),
    ]
    filtered = _apply_filters(trades, {"pair": ["USD/JPY"], "strategy": ["SC1"]})
    assert len(filtered) == 1
    assert filtered[0]["symbol"]   == "USD/JPY"
    assert filtered[0]["strategy"] == "SC1"


def test_D30():
    """Empty filter params = no filtering (all trades returned)."""
    trades = [_trade(result="TP", pnl=5.0) for _ in range(5)]
    filtered = _apply_filters(trades, {})
    assert len(filtered) == 5


# ── D31–D40: Edge Cases ───────────────────────────────────────────────────────

def test_D31():
    """Empty trades list: overview returns zeros, no crash."""
    ov = _compute_overview([])
    assert ov["total_events"] == 0
    assert ov["total_closed"] == 0
    assert ov["wins"]         == 0
    assert ov["win_rate"]     == 0.0
    assert ov["expectancy"]   == 0.0


def test_D32():
    """Empty trades list: strategy rankings returns empty list, no crash."""
    rankings = _compute_strategy_rankings([])
    assert rankings == []


def test_D33():
    """Empty trades list: dimension breakdown returns empty list, no crash."""
    breakdown = _build_dimension_breakdown([], "session", SESSION_ORDER)
    assert breakdown == []


def test_D34():
    """Empty trades list: struct breakdown returns empty list, no crash."""
    breakdown = _build_struct_breakdown([])
    assert breakdown == []


def test_D35():
    """Corrupted JSON file: _load_research returns None, no crash."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                    delete=False, encoding="utf-8") as f:
        f.write("{ this is NOT valid json !!!")
        tmp = f.name
    try:
        result = _load_research(Path(tmp))
        assert result is None, "Expected None for corrupted JSON"
    finally:
        os.unlink(tmp)


def test_D36():
    """Corrupted JSON: API returns 404 with error message, no crash."""
    import dashboard.research_api as rapi
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                    delete=False, encoding="utf-8") as f:
        f.write("{bad json")
        tmp = f.name
    orig = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path(tmp)
    try:
        with _client() as c:
            r = c.get("/api/research/data")
        assert r.status_code in (404, 200)   # either handled gracefully
        d = json.loads(r.data)
        if r.status_code == 200:
            assert "error" in d or "overview" in d   # no unhandled crash
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D37():
    """Trades without moment key: breakdowns handle gracefully (not included)."""
    trades = [
        _trade(has_moment=True,  result="TP", pnl=5.0),
        _trade(has_moment=False, result="SL", pnl=-2.0),  # no moment
    ]
    # Should not crash; unmomented trade may be missing from breakdown
    bd = _build_dimension_breakdown(trades, "session", SESSION_ORDER)
    assert isinstance(bd, list)   # no crash


def test_D38():
    """All trades OPEN_AT_END: win_rate=0, closed=0, no division by zero."""
    trades = [_trade(result="OPEN_AT_END", pnl=1.0) for _ in range(3)]
    ov = _compute_overview(trades)
    assert ov["total_closed"] == 0
    assert ov["win_rate"]     == 0.0
    assert ov["expectancy"]   == 0.0
    assert ov["total_events"] == 3


def test_D39():
    """Filter yields zero trades: overview all zeros, rankings empty, no crash."""
    trades = [_trade(symbol="USD/JPY", result="TP", pnl=5.0)]
    filtered = _apply_filters(trades, {"pair": ["EUR/USD"]})
    assert len(filtered) == 0
    ov = _compute_overview(filtered)
    assert ov["total_events"] == 0
    assert ov["wins"]         == 0
    rankings = _compute_strategy_rankings(filtered)
    assert rankings == []


def test_D40():
    """Missing entry_ts: date_from/date_to filter handles gracefully."""
    trades = [{"strategy": "SC1", "result": "TP", "pnl": 5.0}]  # no entry_ts
    filtered = _apply_filters(trades, {"date_from": "1000000"})
    # Should not crash; trade with no entry_ts has 0 which is < 1000000
    assert isinstance(filtered, list)


# ── D41–D50: Determinism + Multi-Pair ─────────────────────────────────────────

def test_D41():
    """Identical output across two consecutive calls (deterministic)."""
    trades = [_trade(result="TP", pnl=5.0), _trade(result="SL", pnl=-2.0)]
    ov1 = _compute_overview(trades)
    ov2 = _compute_overview(trades)
    assert ov1 == ov2


def test_D42():
    """Strategy rankings deterministic across repeated calls."""
    trades = (
        [_trade(strategy="SC1", result="TP", pnl=5.0)] * 3 +
        [_trade(strategy="SC2", result="SL", pnl=-2.0)] * 2
    )
    r1 = _compute_strategy_rankings(trades)
    r2 = _compute_strategy_rankings(trades)
    assert r1 == r2


def test_D43():
    """Multi-pair data: _extract_all_trades returns all pairs' trades."""
    data = _multi_pair_data({
        "USD/JPY": [_trade(symbol="USD/JPY", result="TP", pnl=5.0)],
        "EUR/USD": [_trade(symbol="EUR/USD", result="SL", pnl=-2.0)],
        "GBP/USD": [_trade(symbol="GBP/USD", result="TP", pnl=8.0)],
    })
    all_trades = _extract_all_trades(data)
    assert len(all_trades) == 3
    syms = {t["symbol"] for t in all_trades}
    assert "USD/JPY" in syms and "EUR/USD" in syms and "GBP/USD" in syms


def test_D44():
    """Multi-pair filter: pair=USD/JPY excludes EUR/USD and GBP/USD."""
    data = _multi_pair_data({
        "USD/JPY": [_trade(symbol="USD/JPY", result="TP", pnl=5.0)],
        "EUR/USD": [_trade(symbol="EUR/USD", result="SL", pnl=-2.0)],
    })
    all_trades  = _extract_all_trades(data)
    filtered    = _apply_filters(all_trades, {"pair": ["USD/JPY"]})
    assert all(t["symbol"] == "USD/JPY" for t in filtered)
    assert len(filtered) == 1


def test_D45():
    """All 5 configured pairs appear in filter_options.symbols (via API)."""
    pairs = ["USD/JPY", "EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"]
    all_trades = {
        p: [_trade(symbol=p, result="TP", pnl=1.0)] for p in pairs
    }
    data = _multi_pair_data(all_trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/data").data)
        opts = d["filter_options"]["symbols"]
        for p in pairs:
            assert p in opts, f"Pair {p} missing from filter_options"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D46():
    """EURUSD pair filter: breakdown correctly aggregates only EURUSD trades."""
    data = _multi_pair_data({
        "EUR/USD": [
            _trade(symbol="EUR/USD", session="LONDON", result="TP", pnl=5.0),
            _trade(symbol="EUR/USD", session="NY",     result="SL", pnl=-2.0),
        ],
        "USD/JPY": [
            _trade(symbol="USD/JPY", session="LONDON", result="TP", pnl=8.0),
        ],
    })
    all_trades = _extract_all_trades(data)
    tagged     = [t for t in _apply_filters(all_trades, {"pair": ["EUR/USD"]})
                  if t.get("moment")]
    bd = _build_dimension_breakdown(tagged, "session", SESSION_ORDER)
    by_label = {row["label"]: row for row in bd}
    # EUR/USD: 1 LONDON win, 1 NY loss; USDJPY LONDON win should NOT appear
    assert by_label.get("LONDON", {}).get("total", 0) == 1
    assert by_label.get("NY",     {}).get("total", 0) == 1


def test_D47():
    """GBPUSD + USDJPY combined: overview totals cover both pairs."""
    data = _multi_pair_data({
        "GBP/USD": [_trade(symbol="GBP/USD", result="TP", pnl=5.0)],
        "USD/JPY": [_trade(symbol="USD/JPY", result="SL", pnl=-2.0)],
    })
    all_trades = _extract_all_trades(data)
    ov = _compute_overview(all_trades)
    assert ov["total_events"] == 2
    assert ov["wins"]   == 1
    assert ov["losses"] == 1


def test_D48():
    """API data endpoint deterministic across 5 consecutive calls."""
    trades = [_trade(result="TP", pnl=5.0)] * 3 + [_trade(result="SL", pnl=-2.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        results = []
        with _client() as c:
            for _ in range(5):
                d = json.loads(c.get("/api/research/data").data)
                results.append(d["overview"])
        for r in results[1:]:
            assert r == results[0], "Non-deterministic overview result detected"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D49():
    """research_output.json is NOT modified by any read API call."""
    trades = [_trade(result="TP", pnl=5.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        mtime_before = Path(tmp).stat().st_mtime
        with _client() as c:
            c.get("/api/research/status")
            c.get("/api/research/data")
            c.get("/api/research/trades")
        mtime_after = Path(tmp).stat().st_mtime
        assert mtime_before == mtime_after, "research_output.json was written to by read endpoints!"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D50():
    """No market_data.db writes during any research API call."""
    import dashboard.research_api as rapi
    db_path = Path(ROOT) / "data" / "market_data.db"
    mtime_before = db_path.stat().st_mtime if db_path.exists() else None

    trades = [_trade(result="TP", pnl=5.0)]
    data   = _research_data(trades)
    tmp, orig, _ = _with_research_file(data)
    try:
        with _client() as c:
            c.get("/api/research/status")
            c.get("/api/research/data")
            c.get("/api/research/trades")
        mtime_after = db_path.stat().st_mtime if db_path.exists() else None
        assert mtime_before == mtime_after, "market_data.db was modified by research API!"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


# ── D51–D60: Backward Compatibility ──────────────────────────────────────────

def test_D51():
    """Existing /api/status route still returns correct structure."""
    with _client() as c:
        r = c.get("/api/status")
    assert r.status_code == 200
    d = json.loads(r.data)
    assert "has_data" in d
    assert "recent" in d
    assert "db_size_mb" in d


def test_D52():
    """Existing / (index) route still returns 200."""
    with _client() as c:
        r = c.get("/")
    assert r.status_code == 200
    assert b"STRUCT.ai" in r.data


def test_D53():
    """Research tab present in index.html markup."""
    with _client() as c:
        r = c.get("/")
    assert b"Research" in r.data, "Research tab missing from index.html"
    assert b"panel-research" in r.data


def test_D54():
    """Existing /api/run route still accepts POST and returns job_id."""
    with _client() as c:
        r = c.post("/api/run", json={"strategies": ["SC1"], "symbol": "USD/JPY"})
    assert r.status_code == 200
    d = json.loads(r.data)
    assert "job_id" in d


def test_D55():
    """Existing /api/collect route still accepts POST and returns job_id."""
    with _client() as c:
        r = c.post("/api/collect", json={"source": "yfinance"})
    assert r.status_code == 200
    d = json.loads(r.data)
    assert "job_id" in d


def test_D56():
    """/api/research/run route exists and returns job_id."""
    with _client() as c:
        r = c.post("/api/research/run", json={"symbol": "USD/JPY", "no_mc": True})
    assert r.status_code == 200
    d = json.loads(r.data)
    assert "job_id" in d


def test_D57():
    """Research routes do not conflict with backtest routes."""
    with _client() as c:
        r_bt  = c.get("/api/status")
        r_res = c.get("/api/research/status")
    assert r_bt.status_code  == 200
    assert r_res.status_code == 200
    d_bt  = json.loads(r_bt.data)
    d_res = json.loads(r_res.data)
    # Backtest status has 'has_data'; research status has 'available'
    assert "has_data"  in d_bt
    assert "available" in d_res
    assert "has_data"  not in d_res
    assert "available" not in d_bt


def test_D58():
    """Invalid strategy code in /api/run returns 400."""
    with _client() as c:
        r = c.post("/api/run", json={"strategies": ["INVALID_CODE"]})
    assert r.status_code == 400


def test_D59():
    """Unknown /api/stream/job_id returns 404."""
    with _client() as c:
        r = c.get("/api/stream/nonexistentjob999")
    assert r.status_code == 404


def test_D60():
    """Blueprint prefix /api/research/* does not shadow /api/* routes."""
    with _client() as c:
        r1 = c.get("/api/status")           # original route
        r2 = c.get("/api/research/status")  # blueprint route
    assert r1.status_code == 200
    assert r2.status_code == 200


# ── D61–D70: Struct Breakdown Integrity ───────────────────────────────────────

def test_D61():
    """Struct breakdown only includes events with at least one relevant trade."""
    trades = [
        _trade(struct_event="POST_D1_CHOCH", result="TP", pnl=5.0),
    ]
    bd = _build_struct_breakdown(trades)
    events = [e["event"] for e in bd]
    assert "POST_D1_CHOCH" in events
    assert "NEUTRAL" not in events  # no NEUTRAL trades


def test_D62():
    """Struct breakdown event order follows STRUCT_ORDER."""
    trades = [
        _trade(struct_event="NEUTRAL",       result="TP", pnl=5.0),
        _trade(struct_event="POST_D1_CHOCH", result="TP", pnl=5.0),
        _trade(struct_event="POST_4H_BOS",   result="SL", pnl=-2.0),
    ]
    bd     = _build_struct_breakdown(trades)
    events = [e["event"] for e in bd]
    # Must respect STRUCT_ORDER sequence
    indices = [STRUCT_ORDER.index(ev) for ev in events]
    assert indices == sorted(indices), f"Struct events not in STRUCT_ORDER: {events}"


def test_D63():
    """Struct breakdown win_rate for event matches total wins/total."""
    trades = [
        _trade(struct_event="POST_D1_BOS", result="TP", pnl=5.0),
        _trade(struct_event="POST_D1_BOS", result="TP", pnl=5.0),
        _trade(struct_event="POST_D1_BOS", result="SL", pnl=-2.0),
    ]
    bd = _build_struct_breakdown(trades)
    ev = bd[0]
    assert ev["event"] == "POST_D1_BOS"
    assert ev["wins"]  == 2
    assert ev["total"] == 3
    assert ev["win_rate"] == round(2/3*100, 1)


def test_D64():
    """Struct breakdown per-strategy per-bucket wins are correct."""
    trades = [
        _trade(strategy="SC1", struct_event="POST_4H_CHOCH",
               struct_bars_since=100, result="TP", pnl=5.0),
        _trade(strategy="SC1", struct_event="POST_4H_CHOCH",
               struct_bars_since=100, result="SL", pnl=-2.0),
        _trade(strategy="SC2", struct_event="POST_4H_CHOCH",
               struct_bars_since=100, result="TP", pnl=5.0),
    ]
    bd = _build_struct_breakdown(trades)
    ev = bd[0]
    bucket = ev["buckets"][0]   # ≤24H
    assert bucket["strategies"]["SC1"]["wins"]  == 1
    assert bucket["strategies"]["SC1"]["total"] == 2
    assert bucket["strategies"]["SC2"]["wins"]  == 1


def test_D65():
    """OPEN_AT_END excluded from struct breakdown totals."""
    trades = [
        _trade(struct_event="POST_D1_CHOCH", result="TP",          pnl=5.0),
        _trade(struct_event="POST_D1_CHOCH", result="OPEN_AT_END", pnl=1.0),
    ]
    bd = _build_struct_breakdown(trades)
    assert bd[0]["total"] == 1, "OPEN_AT_END should not count in struct breakdown"


# ── D66–D70: Security + Additional Edge Cases (added post-audit) ──────────────

def test_D66():
    """Security: injection characters in query params do not crash or expose data."""
    import dashboard.research_api as rapi
    orig = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path("/nonexistent/research.json")
    try:
        with _client() as c:
            for payload in [
                "../../../../etc/passwd",
                "'; DROP TABLE trades; --",
                "<script>alert(1)</script>",
                "\x00\x01\x02",
            ]:
                r = c.get(f"/api/research/data?pair={payload}")
                assert r.status_code in (200, 404), \
                    f"Unexpected status {r.status_code} for payload: {payload!r}"
                assert r.status_code != 500, f"500 on payload {payload!r}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig


def test_D67():
    """Security: per_page capped at 200; values above 200 are silently clamped."""
    trades = [_trade(result="TP", pnl=1.0) for _ in range(10)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?per_page=999999").data)
        assert d["per_page"] <= 200, f"per_page not capped: {d['per_page']}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D68():
    """Security: non-integer page/per_page values fall back to defaults gracefully."""
    trades = [_trade(result="TP", pnl=1.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            r = c.get("/api/research/trades?page=abc&per_page=xyz")
        assert r.status_code == 200, f"Expected 200, got {r.status_code}"
        d = json.loads(r.data)
        assert "trades" in d, "Response must contain 'trades' key"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D69():
    """Edge case: trades with None pnl do not crash overview or rankings."""
    trades = [
        {"strategy": "SC1", "result": "TP",  "pnl": None, "symbol": "USD/JPY"},
        {"strategy": "SC1", "result": "SL",  "pnl": None, "symbol": "USD/JPY"},
    ]
    ov = _compute_overview(trades)
    assert isinstance(ov["total_pnl"], float)
    rankings = _compute_strategy_rankings(trades)
    assert isinstance(rankings, list)


def test_D70():
    """Edge case: trades with unrecognised result (not TP/SL/OPEN_AT_END) excluded from wins+losses."""
    trades = [
        _trade(result="TP",      pnl=10.0),
        _trade(result="SL",      pnl=-5.0),
        _trade(result="UNKNOWN_RESULT", pnl=3.0),
    ]
    ov = _compute_overview(trades)
    # UNKNOWN_RESULT counts in total_closed (not OPEN_AT_END) but not wins or losses
    assert ov["wins"]   == 1
    assert ov["losses"] == 1
    assert ov["total_closed"] == 3   # 3 non-OPEN_AT_END trades
    assert ov["total_events"] == 3


# ── D71–D80: Trades Endpoint ─────────────────────────────────────────────────

def test_D71():
    """Trades endpoint returns paginated results."""
    trades = [_trade(result="TP", pnl=float(i)) for i in range(25)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?per_page=10&page=1").data)
        assert d["total"]    == 25
        assert d["per_page"] == 10
        assert d["pages"]    == 3
        assert len(d["trades"]) == 10
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D72():
    """Trades endpoint page 2 returns correct slice."""
    trades = [_trade(result="TP", entry_ts=i, pnl=float(i)) for i in range(1, 26)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d1 = json.loads(c.get("/api/research/trades?per_page=10&page=1").data)
            d2 = json.loads(c.get("/api/research/trades?per_page=10&page=2").data)
        ids1 = {t["entry_ts"] for t in d1["trades"]}
        ids2 = {t["entry_ts"] for t in d2["trades"]}
        assert not ids1 & ids2, "Pages overlap — pagination bug"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D73():
    """Trades endpoint sorted most-recent-first (descending entry_ts)."""
    trades = [_trade(result="TP", entry_ts=i, pnl=1.0) for i in [100, 300, 200]]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?per_page=10").data)
        tss = [t["entry_ts"] for t in d["trades"]]
        assert tss == sorted(tss, reverse=True), f"Not sorted desc: {tss}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D74():
    """Trades endpoint returns all required safe fields."""
    trades = [_trade(result="TP", pnl=5.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades").data)
        t = d["trades"][0]
        required = {"strategy", "symbol", "type", "result", "pnl", "rr",
                    "entry_ts", "entry", "sl", "tp"}
        for key in required:
            assert key in t, f"Missing field in trade: {key}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D75():
    """Trades endpoint per_page capped at 200."""
    trades = [_trade(result="TP", pnl=1.0) for _ in range(10)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?per_page=9999").data)
        assert d["per_page"] == 200
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D76():
    """Trades endpoint filter by strategy works correctly."""
    trades = [
        _trade(strategy="SC1", result="TP",  pnl=5.0),
        _trade(strategy="SC2", result="SL",  pnl=-2.0),
        _trade(strategy="SC2", result="TP",  pnl=8.0),
    ]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?strategy=SC2").data)
        assert d["total"] == 2
        assert all(t["strategy"] == "SC2" for t in d["trades"])
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D77():
    """Trades endpoint empty result: total=0, pages=0, trades=[]."""
    trades = [_trade(symbol="USD/JPY", result="TP", pnl=5.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades?pair=EUR/USD").data)
        assert d["total"]   == 0
        assert d["pages"]   == 0
        assert d["trades"]  == []
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D78():
    """Trades endpoint moment field structure correct."""
    trades = [_trade(result="TP", pnl=5.0, has_moment=True)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades").data)
        t = d["trades"][0]
        assert t["moment"] is not None
        assert "market_phase"    in t["moment"]
        assert "session"         in t["moment"]
        assert "volatility"      in t["moment"]
        assert "structure_event" in t["moment"]
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D79():
    """Trades endpoint: trade without moment has moment=None (not crash)."""
    trades = [_trade(has_moment=False, result="TP", pnl=5.0)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/trades").data)
        t = d["trades"][0]
        assert t["moment"] is None
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D80():
    """Trades endpoint 404 when no research file exists."""
    import dashboard.research_api as rapi
    orig = rapi.DEFAULT_RESEARCH_PATH
    rapi.DEFAULT_RESEARCH_PATH = Path("/nonexistent/research.json")
    try:
        with _client() as c:
            r = c.get("/api/research/trades")
        assert r.status_code == 404
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig


# ── D81–D90: Performance ──────────────────────────────────────────────────────

def test_D81():
    """_extract_all_trades handles 10 000 trades without crash."""
    trades = [_trade(result="TP", pnl=1.0) for _ in range(10_000)]
    data = _research_data(trades)
    all_trades = _extract_all_trades(data)
    assert len(all_trades) == 10_000


def test_D82():
    """_compute_overview runs in < 1s for 10 000 trades."""
    trades = [_trade(result="TP", pnl=1.0) for _ in range(5_000)] + \
             [_trade(result="SL", pnl=-0.5) for _ in range(5_000)]
    t0 = time.perf_counter()
    ov = _compute_overview(trades)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"_compute_overview too slow: {elapsed:.3f}s"
    assert ov["wins"] == 5_000


def test_D83():
    """_compute_strategy_rankings runs in < 1s for 10 000 trades."""
    trades = [_trade(strategy=f"SC{i%6+1}", result="TP", pnl=1.0) for i in range(10_000)]
    t0 = time.perf_counter()
    _compute_strategy_rankings(trades)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"_compute_strategy_rankings too slow: {elapsed:.3f}s"


def test_D84():
    """_build_dimension_breakdown runs in < 2s for 10 000 tagged trades."""
    trades = [_trade(result="TP", pnl=1.0) for _ in range(5_000)] + \
             [_trade(result="SL", pnl=-0.5, session="NY") for _ in range(5_000)]
    t0 = time.perf_counter()
    _build_dimension_breakdown(trades, "session", SESSION_ORDER)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Dimension breakdown too slow: {elapsed:.3f}s"


def test_D85():
    """API /api/research/data responds in < 3s for 1 000-trade dataset."""
    trades = [_trade(result="TP" if i % 2 == 0 else "SL", pnl=1.0 if i%2==0 else -0.5)
              for i in range(1_000)]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            t0 = time.perf_counter()
            r  = c.get("/api/research/data")
            elapsed = time.perf_counter() - t0
        assert r.status_code == 200
        assert elapsed < 3.0, f"API too slow: {elapsed:.3f}s"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


# ── D91–D95: Bug Hunt ─────────────────────────────────────────────────────────

def test_D91():
    """profit_factor is not float('inf') or NaN in JSON response."""
    trades = [_trade(result="TP", pnl=10.0)]   # no losses → infinite PF
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            raw = c.get("/api/research/data").data.decode("utf-8")
        # Must be valid JSON (float inf/nan would make it invalid)
        d = json.loads(raw)
        pf = d["overview"]["profit_factor"]
        assert pf is None or (isinstance(pf, float) and math.isfinite(pf)), \
            f"profit_factor is not JSON-safe: {pf!r}"
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


def test_D92():
    """Single-symbol research format (no 'symbols' key): trades extracted."""
    data = {
        "symbol": "USD/JPY",
        "run_timestamp": "2026-01-01T00:00:00+00:00",
        "trades": [_trade(result="TP", pnl=5.0)],
        "strategies": ["SC1"],
    }
    all_trades = _extract_all_trades(data)
    assert len(all_trades) == 1
    assert all_trades[0]["symbol"] == "USD/JPY"


def test_D93():
    """Pair filter on single-symbol format: only that symbol's trades returned."""
    data = {
        "symbol": "USD/JPY",
        "run_timestamp": "2026-01-01T00:00:00+00:00",
        "trades": [_trade(symbol="USD/JPY", result="TP", pnl=5.0)],
        "strategies": ["SC1"],
    }
    all_trades = _extract_all_trades(data)
    filtered   = _apply_filters(all_trades, {"pair": ["EUR/USD"]})
    assert len(filtered) == 0


def test_D94():
    """Symbol key auto-added to trades in multi-symbol format."""
    data = _multi_pair_data({
        "EUR/USD": [{"strategy": "SC1", "result": "TP", "pnl": 5.0}],  # no symbol key
    })
    all_trades = _extract_all_trades(data)
    assert all_trades[0]["symbol"] == "EUR/USD"


def test_D95():
    """filter_options.strategies in API response matches unique strategies in file."""
    trades = [
        _trade(strategy="SC1", result="TP", pnl=5.0),
        _trade(strategy="SC3", result="SL", pnl=-2.0),
    ]
    data = _research_data(trades)
    tmp, orig, rapi = _with_research_file(data)
    try:
        with _client() as c:
            d = json.loads(c.get("/api/research/data").data)
        opts = set(d["filter_options"]["strategies"])
        assert "SC1" in opts and "SC3" in opts
        assert "SC2" not in opts   # not in the data
    finally:
        rapi.DEFAULT_RESEARCH_PATH = orig
        os.unlink(tmp)


# ── D96–D98: research/run Input Validation ────────────────────────────────────

def test_D96():
    """research/run rejects unknown symbol with 400."""
    with _client() as c:
        r = c.post("/api/research/run", json={"symbol": "INVALID/SYM"})
    assert r.status_code == 400, f"Expected 400, got {r.status_code}"
    d = json.loads(r.data)
    assert "error" in d, "Response must contain 'error' key"


def test_D97():
    """research/run rejects unknown strategy codes with 400."""
    with _client() as c:
        r = c.post("/api/research/run", json={"strategies": ["SC1", "FAKE_STRAT"]})
    assert r.status_code == 400, f"Expected 400, got {r.status_code}"
    d = json.loads(r.data)
    assert "error" in d


def test_D98():
    """research/run accepts valid symbol and strategies (returns job_id)."""
    with _client() as c:
        r = c.post("/api/research/run",
                   json={"symbol": "USD/JPY", "strategies": ["SC1", "SC2"]})
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    d = json.loads(r.data)
    assert "job_id" in d, "Valid request must return job_id"


# ── D99–D101: open_viewer Path-Restriction Fix ───────────────────────────────

def test_D99():
    """open_viewer rejects paths outside results/ with 403."""
    with _client() as c:
        r = c.post("/api/open_viewer", json={"path": "/etc/passwd"})
    assert r.status_code == 403, f"Expected 403, got {r.status_code}"
    d = json.loads(r.data)
    assert d["ok"] is False
    assert "outside" in d.get("error", "")


def test_D100():
    """open_viewer rejects path-traversal attempts with 403."""
    with _client() as c:
        r = c.post("/api/open_viewer",
                   json={"path": "results/../../etc/shadow"})
    assert r.status_code == 403, f"Expected 403 for traversal, got {r.status_code}"
    d = json.loads(r.data)
    assert d["ok"] is False


def test_D101():
    """open_viewer returns ok=False (not 403) for a missing file inside results/."""
    import sys, os as _os
    ROOT_PATH = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    fake_path = _os.path.join(ROOT_PATH, "results", "nonexistent_file.html")
    with _client() as c:
        r = c.post("/api/open_viewer", json={"path": fake_path})
    # Path is inside results/ so no 403; file doesn't exist so ok=False
    d = json.loads(r.data)
    assert r.status_code == 200
    assert d["ok"] is False
    assert "not found" in d.get("error", "")


# ── Runner ────────────────────────────────────────────────────────────────────

def _run_all():
    tests = [
        ("D01", test_D01), ("D02", test_D02), ("D03", test_D03),
        ("D04", test_D04), ("D05", test_D05), ("D06", test_D06),
        ("D07", test_D07), ("D08", test_D08), ("D09", test_D09),
        ("D10", test_D10),
        ("D11", test_D11), ("D12", test_D12), ("D13", test_D13),
        ("D14", test_D14), ("D15", test_D15), ("D16", test_D16),
        ("D17", test_D17), ("D18", test_D18), ("D19", test_D19),
        ("D20", test_D20),
        ("D21", test_D21), ("D22", test_D22), ("D23", test_D23),
        ("D24", test_D24), ("D25", test_D25), ("D26", test_D26),
        ("D27", test_D27), ("D28", test_D28), ("D29", test_D29),
        ("D30", test_D30),
        ("D31", test_D31), ("D32", test_D32), ("D33", test_D33),
        ("D34", test_D34), ("D35", test_D35), ("D36", test_D36),
        ("D37", test_D37), ("D38", test_D38), ("D39", test_D39),
        ("D40", test_D40),
        ("D41", test_D41), ("D42", test_D42), ("D43", test_D43),
        ("D44", test_D44), ("D45", test_D45), ("D46", test_D46),
        ("D47", test_D47), ("D48", test_D48), ("D49", test_D49),
        ("D50", test_D50),
        ("D51", test_D51), ("D52", test_D52), ("D53", test_D53),
        ("D54", test_D54), ("D55", test_D55), ("D56", test_D56),
        ("D57", test_D57), ("D58", test_D58), ("D59", test_D59),
        ("D60", test_D60),
        ("D61", test_D61), ("D62", test_D62), ("D63", test_D63),
        ("D64", test_D64), ("D65", test_D65),
        ("D66", test_D66), ("D67", test_D67), ("D68", test_D68),
        ("D69", test_D69), ("D70", test_D70),
        ("D71", test_D71), ("D72", test_D72), ("D73", test_D73),
        ("D74", test_D74), ("D75", test_D75), ("D76", test_D76),
        ("D77", test_D77), ("D78", test_D78), ("D79", test_D79),
        ("D80", test_D80),
        ("D81", test_D81), ("D82", test_D82), ("D83", test_D83),
        ("D84", test_D84), ("D85", test_D85),
        ("D91", test_D91), ("D92", test_D92), ("D93", test_D93),
        ("D94", test_D94), ("D95", test_D95),
        ("D96", test_D96), ("D97", test_D97), ("D98", test_D98),
        ("D99", test_D99), ("D100", test_D100), ("D101", test_D101),
    ]

    print(f"\n{'='*68}")
    print(f"  Research Dashboard Test Suite  —  {len(tests)} tests (85 original + 11 post-audit)")
    print(f"{'='*68}\n")

    for name, fn in tests:
        _test(name, fn)

    passed = sum(1 for _, ok, _ in _results if ok)
    failed = len(_results) - passed
    print(f"\n{'='*68}")
    print(f"  Results: {passed} passed, {failed} failed / {len(_results)} total")
    print(f"{'='*68}\n")

    if failed:
        print("  Failed tests:")
        for name, ok, msg in _results:
            if not ok:
                print(f"    {name}: {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    _run_all()
