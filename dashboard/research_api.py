"""
dashboard/research_api.py — Research Dashboard API
===================================================
Flask Blueprint serving /api/research/* endpoints.

SOURCE-OF-TRUTH POLICY
-----------------------
All data is read from research_output.json — the file written by run_research.py.
This blueprint performs NO independent backtesting or strategy-logic calculations.
Breakdown matrices are built using the same _build_matrix() helper from
report_generator.py so no formula is duplicated.

Stats that are already present in research_output.json (win_rate, total_pnl,
profit_factor per symbol) are passed through verbatim.  Stats that require
cross-symbol or cross-filter aggregation (overview totals, expectancy) are
derived directly from the validated trade list — the same source used by
report_generator.py.

OPEN_AT_END trades are excluded from all win/loss/rate calculations, matching
the behaviour of report_generator._build_matrix().
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from flask import Blueprint, jsonify, request

# ── Path bootstrap ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import breakdown builder from report_generator — single source of truth
from research.report_generator import (
    _build_matrix,
    PHASE_ORDER,
    SESSION_ORDER,
    STRUCT_ORDER,
    VOL_ORDER,
)

research_bp = Blueprint("research", __name__, url_prefix="/api/research")

DEFAULT_RESEARCH_PATH = ROOT / "research_output.json"


# ── Data loading ───────────────────────────────────────────────────────────────

def _load_research(path: Path | None = None) -> dict | None:
    """
    Load research_output.json and return the parsed dict.
    Returns None if the file is missing or cannot be parsed.
    Never raises — callers must check for None.
    """
    fpath = path or DEFAULT_RESEARCH_PATH
    if not fpath.exists():
        return None
    try:
        with open(fpath, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _extract_all_trades(data: dict) -> list[dict]:
    """
    Extract every trade from either research output format:
      • Single-symbol:  {"trades": [...], "symbol": "USD/JPY", ...}
      • Multi-symbol:   {"symbols": {"USD/JPY": {"trades": [...]}, ...}, ...}

    Adds a "symbol" key to each trade if not already present.
    Returns a flat list — does NOT filter or modify existing fields.
    """
    trades: list[dict] = []
    if "trades" in data:
        sym = data.get("symbol", "UNKNOWN")
        for t in data["trades"]:
            t.setdefault("symbol", sym)
            trades.append(t)
    elif "symbols" in data:
        for sym, sym_data in data["symbols"].items():
            if not isinstance(sym_data, dict) or "error" in sym_data:
                continue
            for t in sym_data.get("trades", []):
                t.setdefault("symbol", sym)
                trades.append(t)
    return trades


# ── Filtering ─────────────────────────────────────────────────────────────────

def _apply_filters(trades: list[dict], params: dict) -> list[dict]:
    """
    Filter a trade list by the supplied params dict.  Returns a new list;
    the input list is never mutated.

    Supported keys (all optional, None/empty string = no filter):
      pair         list[str]   e.g. ["USD/JPY", "EUR/USD"]
      strategy     list[str]
      session      list[str]
      phase        list[str]   → moment.market_phase
      volatility   list[str]   → moment.volatility
      struct_event list[str]   → moment.structure_event
      date_from    int         unix timestamp (inclusive)
      date_to      int         unix timestamp (inclusive)
    """
    result = trades

    if params.get("pair"):
        valid = set(params["pair"])
        result = [t for t in result if t.get("symbol") in valid]

    if params.get("strategy"):
        valid = set(params["strategy"])
        result = [t for t in result if t.get("strategy") in valid]

    if params.get("session"):
        valid = set(params["session"])
        result = [t for t in result
                  if (t.get("moment") or {}).get("session") in valid]

    if params.get("phase"):
        valid = set(params["phase"])
        result = [t for t in result
                  if (t.get("moment") or {}).get("market_phase") in valid]

    if params.get("volatility"):
        valid = set(params["volatility"])
        result = [t for t in result
                  if (t.get("moment") or {}).get("volatility") in valid]

    if params.get("struct_event"):
        valid = set(params["struct_event"])
        result = [t for t in result
                  if (t.get("moment") or {}).get("structure_event") in valid]

    if params.get("date_from") is not None:
        try:
            ts_from = int(params["date_from"])
            result = [t for t in result if (t.get("entry_ts") or 0) >= ts_from]
        except (ValueError, TypeError):
            pass

    if params.get("date_to") is not None:
        try:
            ts_to = int(params["date_to"])
            result = [t for t in result if (t.get("entry_ts") or 0) <= ts_to]
        except (ValueError, TypeError):
            pass

    return result


# ── Statistics ─────────────────────────────────────────────────────────────────

def _compute_overview(trades: list[dict]) -> dict:
    """
    Compute overview statistics from a (possibly filtered) trade list.

    Policy:
      • OPEN_AT_END trades are excluded from all closed-trade metrics.
        This matches report_generator._build_matrix() and _compute_stats().
      • profit_factor = gross_profit / gross_loss; None when no losses exist
        and there are wins (avoids serialising float('inf') into JSON).
      • expectancy = total_pnl / closed_trade_count.
    """
    total_events = len(trades)
    closed  = [t for t in trades if t.get("result") not in ("OPEN_AT_END", None)]
    wins    = [t for t in closed  if t.get("result") == "TP"]
    losses  = [t for t in closed  if t.get("result") == "SL"]
    n_closed = len(closed)
    n_wins   = len(wins)
    n_losses = len(losses)

    win_rate = (n_wins / n_closed * 100) if n_closed else 0.0

    # Use `(v or 0.0)` so that explicit None values (key present, value null)
    # are treated as zero — t.get("pnl", 0.0) returns None when the key exists.
    gross_profit = sum((t.get("pnl") or 0.0) for t in wins)
    gross_loss   = abs(sum((t.get("pnl") or 0.0) for t in losses))
    if gross_loss > 0:
        pf_raw = gross_profit / gross_loss
        profit_factor: float | None = round(pf_raw, 3)
    elif gross_profit > 0:
        profit_factor = None   # infinite — no losses
    else:
        profit_factor = 0.0

    total_pnl  = sum((t.get("pnl") or 0.0) for t in closed)
    expectancy = (total_pnl / n_closed) if n_closed else 0.0
    avg_rr     = (sum((t.get("rr") or 0.0) for t in closed) / n_closed) if n_closed else 0.0

    return {
        "total_events":   total_events,
        "total_closed":   n_closed,
        "wins":           n_wins,
        "losses":         n_losses,
        "win_rate":       round(win_rate,    2),
        "profit_factor":  profit_factor,
        "total_pnl":      round(total_pnl,   3),
        "expectancy":     round(expectancy,  3),
        "avg_rr":         round(avg_rr,      3),
    }


def _compute_strategy_rankings(trades: list[dict]) -> list[dict]:
    """
    Per-strategy aggregated stats.  OPEN_AT_END excluded.
    Returned list is sorted by win_rate descending.
    """
    agg: dict[str, dict] = defaultdict(lambda: {
        "wins": 0, "losses": 0, "total": 0,
        "gross_profit": 0.0, "gross_loss": 0.0, "total_pnl": 0.0,
    })

    for t in trades:
        if t.get("result") == "OPEN_AT_END":
            continue
        code = t.get("strategy", "UNKNOWN")
        s = agg[code]
        s["total"]     += 1
        s["total_pnl"] += (t.get("pnl") or 0.0)
        if t.get("result") == "TP":
            s["wins"]         += 1
            s["gross_profit"] += (t.get("pnl") or 0.0)
        elif t.get("result") == "SL":
            s["losses"]     += 1
            s["gross_loss"] += abs(t.get("pnl") or 0.0)

    rows: list[dict] = []
    for code, s in sorted(agg.items()):
        n  = s["total"]
        wr = (s["wins"] / n * 100) if n else 0.0
        if s["gross_loss"] > 0:
            pf: float | None = round(s["gross_profit"] / s["gross_loss"], 3)
        elif s["gross_profit"] > 0:
            pf = None   # no losses, infinite PF
        else:
            pf = 0.0
        exp = round(s["total_pnl"] / n, 3) if n else 0.0
        rows.append({
            "strategy":      code,
            "total":         n,
            "wins":          s["wins"],
            "losses":        s["losses"],
            "win_rate":      round(wr, 2),
            "profit_factor": pf,
            "expectancy":    exp,
            "total_pnl":     round(s["total_pnl"], 3),
        })

    return sorted(rows, key=lambda r: r["win_rate"], reverse=True)


def _build_dimension_breakdown(
    trades: list[dict],
    dim_key: str,
    dim_order: list[str],
) -> list[dict]:
    """
    Build a dimension breakdown (session, phase, volatility) using _build_matrix()
    from report_generator (single source of truth for the matrix logic).

    Returns:
      [{"label": str, "wins": int, "total": int, "win_rate": float|None,
        "strategies": {code: {"wins":int,"total":int,"win_rate":float|None}}}, ...]
    """
    strategies = sorted({t.get("strategy", "?") for t in trades
                         if t.get("result") != "OPEN_AT_END"})

    matrix = _build_matrix(trades, dim_key, dim_order, strategies)

    dim_totals: dict[str, dict] = defaultdict(lambda: {"wins": 0, "total": 0})
    for t in trades:
        if t.get("result") == "OPEN_AT_END":
            continue
        val = (t.get("moment") or {}).get(dim_key, "UNKNOWN")
        dim_totals[val]["total"] += 1
        if t.get("result") == "TP":
            dim_totals[val]["wins"] += 1

    result: list[dict] = []
    emitted: set[str] = set()

    for val in dim_order:
        if val not in dim_totals and val not in matrix:
            continue
        emitted.add(val)
        tot = dim_totals.get(val, {"wins": 0, "total": 0})
        n, w = tot["total"], tot["wins"]
        wr = round(w / n * 100, 1) if n else None

        strat_detail: dict[str, dict] = {}
        for code in strategies:
            sw, sn = matrix.get(val, {}).get(code, (0, 0))
            strat_detail[code] = {
                "wins":     sw,
                "total":    sn,
                "win_rate": round(sw / sn * 100, 1) if sn else None,
            }

        result.append({
            "label":      val,
            "wins":       w,
            "total":      n,
            "win_rate":   wr,
            "strategies": strat_detail,
        })

    # Append any values not in the canonical order (e.g. "UNKNOWN")
    for val, tot in dim_totals.items():
        if val in emitted:
            continue
        n, w = tot["total"], tot["wins"]
        result.append({
            "label":      val,
            "wins":       w,
            "total":      n,
            "win_rate":   round(w / n * 100, 1) if n else None,
            "strategies": {},
        })

    return result


def _build_struct_breakdown(trades: list[dict]) -> list[dict]:
    """
    Structure-event breakdown with time-since buckets (≤24H, 24-72H, 72H+).
    Mirrors report_generator._print_struct_breakdown exactly — same bucket
    boundaries (288, 864 bars) and same OPEN_AT_END exclusion.
    """
    BUCKET_DEFS = [
        ("≤ 24H",  0,    288),
        ("24–72H", 288,  864),
        ("72H+",   864, 99_999),
    ]
    strategies = sorted({t.get("strategy", "?") for t in trades
                         if t.get("result") != "OPEN_AT_END"})

    result: list[dict] = []
    for struct_label in STRUCT_ORDER:
        relevant = [
            t for t in trades
            if (t.get("moment") or {}).get("structure_event") == struct_label
            and t.get("result") != "OPEN_AT_END"
        ]
        if not relevant:
            continue

        w_total = sum(1 for t in relevant if t.get("result") == "TP")

        buckets: list[dict] = []
        for b_label, lo, hi in BUCKET_DEFS:
            bucket = [
                t for t in relevant
                if lo <= (t.get("moment") or {}).get("struct_bars_since", 999) < hi
            ]
            if not bucket:
                continue
            bw = sum(1 for t in bucket if t.get("result") == "TP")
            bn = len(bucket)
            strat_detail: dict[str, dict] = {}
            for code in strategies:
                st = [t for t in bucket if t.get("strategy") == code]
                sw = sum(1 for t in st if t.get("result") == "TP")
                strat_detail[code] = {
                    "wins":     sw,
                    "total":    len(st),
                    "win_rate": round(sw / len(st) * 100, 1) if st else None,
                }
            buckets.append({
                "label":      b_label,
                "wins":       bw,
                "total":      bn,
                "win_rate":   round(bw / bn * 100, 1) if bn else None,
                "strategies": strat_detail,
            })

        result.append({
            "event":     struct_label,
            "wins":      w_total,
            "total":     len(relevant),
            "win_rate":  round(w_total / len(relevant) * 100, 1) if relevant else None,
            "buckets":   buckets,
        })

    return result


# ── CSV query-param helper ─────────────────────────────────────────────────────

def _csv_param(key: str) -> list[str] | None:
    """Parse a comma-separated query parameter.  Returns None if absent/empty."""
    raw = request.args.get(key, "").strip()
    if not raw:
        return None
    return [v.strip() for v in raw.split(",") if v.strip()]


def _build_filter_params() -> dict:
    """Collect all filter query-params into a clean dict (None values excluded)."""
    raw = {
        "pair":         _csv_param("pair"),
        "strategy":     _csv_param("strategy"),
        "session":      _csv_param("session"),
        "phase":        _csv_param("phase"),
        "volatility":   _csv_param("volatility"),
        "struct_event": _csv_param("struct_event"),
        "date_from":    request.args.get("date_from"),
        "date_to":      request.args.get("date_to"),
    }
    return {k: v for k, v in raw.items() if v is not None}


# ── Routes ─────────────────────────────────────────────────────────────────────

@research_bp.route("/status")
def research_status():
    """
    Return availability info for research_output.json.
    Safe to call even if no research run has been performed.
    """
    fpath = DEFAULT_RESEARCH_PATH
    if not fpath.exists():
        return jsonify({
            "available": False,
            "message":   "No research_output.json found. Run: python run_research.py",
        })

    data = _load_research(fpath)
    if data is None:
        return jsonify({
            "available": False,
            "message":   "research_output.json exists but could not be parsed (corrupted?).",
        })

    size_kb = round(fpath.stat().st_size / 1024, 1)
    symbols  = list(data.get("symbols", {}).keys()) if "symbols" in data else []
    strats   = data.get("strategies", [])

    return jsonify({
        "available":            True,
        "size_kb":              size_kb,
        "run_timestamp":        data.get("run_timestamp", "unknown"),
        "all_trades_count":     data.get("all_trades_count",    0),
        "tagged_trades_count":  data.get("tagged_trades_count", 0),
        "symbols":              symbols,
        "strategies":           strats,
    })


@research_bp.route("/data")
def research_data():
    """
    Return all research data needed to render the dashboard.
    Applies any query-string filters before computing statistics.

    Query params (all optional, comma-separated for multi-value):
      pair, strategy, session, phase, volatility, struct_event,
      date_from (unix ts), date_to (unix ts)

    Returns:
      meta:           run info + filter echo
      overview:       aggregate KPI stats
      rankings:       per-strategy stats sorted by win_rate
      breakdowns:     session / market_phase / volatility / structure_event
      filter_options: all known values for each filter dimension
    """
    data = _load_research()
    if data is None:
        return jsonify({"error": "No research data available. Run: python run_research.py"}), 404

    all_trades   = _extract_all_trades(data)
    filter_params = _build_filter_params()
    trades        = _apply_filters(all_trades, filter_params)
    tagged        = [t for t in trades if t.get("moment")]

    overview  = _compute_overview(trades)
    rankings  = _compute_strategy_rankings(trades)

    sess_bd   = _build_dimension_breakdown(tagged, "session",      SESSION_ORDER)
    phase_bd  = _build_dimension_breakdown(tagged, "market_phase", PHASE_ORDER)
    vol_bd    = _build_dimension_breakdown(tagged, "volatility",   VOL_ORDER)
    struct_bd = _build_struct_breakdown(tagged)

    all_symbols  = sorted({t.get("symbol",   "UNKNOWN") for t in all_trades})
    all_strats   = sorted({t.get("strategy", "UNKNOWN") for t in all_trades})

    return jsonify({
        "meta": {
            "run_timestamp":  data.get("run_timestamp"),
            "total_in_file":  len(all_trades),
            "after_filter":   len(trades),
            "tagged_count":   len(tagged),
            "active_filters": filter_params,
        },
        "overview": overview,
        "rankings": rankings,
        "breakdowns": {
            "session":         sess_bd,
            "market_phase":    phase_bd,
            "volatility":      vol_bd,
            "structure_event": struct_bd,
        },
        "filter_options": {
            "symbols":      all_symbols,
            "strategies":   all_strats,
            "sessions":     SESSION_ORDER,
            "phases":       PHASE_ORDER,
            "volatility":   VOL_ORDER,
            "struct_events": STRUCT_ORDER,
        },
    })


@research_bp.route("/trades")
def research_trades():
    """
    Return paginated, filtered individual trade list.

    Additional query params:
      page      (default 1)
      per_page  (default 50, max 200)

    Trades sorted by entry_ts descending (most recent first).
    Only safe trade fields are returned — internal engine state is excluded.
    """
    data = _load_research()
    if data is None:
        return jsonify({"error": "No research data available"}), 404

    all_trades    = _extract_all_trades(data)
    filter_params = _build_filter_params()
    trades        = _apply_filters(all_trades, filter_params)

    trades = sorted(trades, key=lambda t: t.get("entry_ts") or 0, reverse=True)

    try:
        page     = max(1, int(request.args.get("page", 1)))
        per_page = min(200, max(1, int(request.args.get("per_page", 50))))
    except (ValueError, TypeError):
        page, per_page = 1, 50

    total      = len(trades)
    start      = (page - 1) * per_page
    page_slice = trades[start: start + per_page]

    safe: list[dict] = []
    for t in page_slice:
        moment = t.get("moment") or {}
        safe.append({
            "strategy":      t.get("strategy"),
            "strategy_name": t.get("strategy_name"),
            "symbol":        t.get("symbol"),
            "type":          t.get("type"),
            "result":        t.get("result"),
            "pnl":           round(t.get("pnl", 0.0), 3),
            "rr":            t.get("rr"),
            "confidence":    t.get("confidence"),
            "entry_ts":      t.get("entry_ts"),
            "exit_ts":       t.get("exit_ts"),
            "entry":         t.get("entry"),
            "sl":            t.get("sl"),
            "tp":            t.get("tp"),
            "lot":           t.get("lot"),
            "moment": {
                "market_phase":      moment.get("market_phase"),
                "session":           moment.get("session"),
                "volatility":        moment.get("volatility"),
                "structure_event":   moment.get("structure_event"),
                "struct_bars_since": moment.get("struct_bars_since"),
                "struct_direction":  moment.get("struct_direction"),
            } if moment else None,
        })

    return jsonify({
        "total":    total,
        "page":     page,
        "per_page": per_page,
        "pages":    math.ceil(total / per_page) if total else 0,
        "trades":   safe,
    })
