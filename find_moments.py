"""
find_moments.py — Market Moment Finder
=======================================
Walks through historical D1 and 4H data for a symbol and date range,
detects major structural events (CHoCH, BOS, phase transitions), and
reports them in chronological order.

Also shows the current market phase and how long ago the last major
structural event occurred.

Usage:
    python find_moments.py --symbol USD/JPY --from 2025-01-01 --to 2026-06-24
    python find_moments.py --symbol EUR/USD
    python find_moments.py --symbol GBP/USD --from 2024-01-01

Options:
    --symbol      Forex pair (default: USD/JPY)
    --from        Start date YYYY-MM-DD (default: earliest available)
    --to          End date   YYYY-MM-DD (default: today)
    --detail      Show all phase transitions, not just major events
    --json        Output raw JSON instead of formatted report
"""

from __future__ import annotations

import sys
import os
import json
import argparse
import datetime
import sqlite3

# Fix: force UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

from backtest_engine import DB_PATH, FRACTAL_GUARD
from research.moment_detector import detect_market_phase, detect_structure_event

import pandas as pd
import numpy as np

# Engine imports (same as backtest_engine.py)
from zigzag_engine    import detect_swings
from structure_engine import classify_structure
from bos_engine       import detect_bos
from choch_engine     import detect_choch


# ── Data loader ───────────────────────────────────────────────────────────────

def _load_tf(symbol: str, tf: str) -> pd.DataFrame:
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}\n"
            "Run: start.bat --collect   to download market data first."
        )
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT ts AS ts_unix, open, high, low, close, volume "
        "FROM ohlcv WHERE symbol=? AND timeframe=? ORDER BY ts",
        conn, params=(symbol, tf),
    )
    conn.close()
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
    return df


# ── Snapshot builder ──────────────────────────────────────────────────────────

_LOOKBACK = 200   # candles fed to each engine call

def _build_tf_snapshot(df_full: pd.DataFrame, end_idx: int, tf: str) -> dict:
    """
    Run all structure engines on a [end_idx - LOOKBACK : end_idx] window.
    Returns {"structure": [...], "bos": [...], "choch": [...]}
    Mirrors build_state() logic for D1/4H so results are consistent.
    """
    start = max(0, end_idx - _LOOKBACK)
    sl    = df_full.iloc[start:end_idx].reset_index(drop=True)
    if len(sl) < 10:
        return {"structure": [], "bos": [], "choch": []}

    _fractal_n = 3 if tf in ("D1", "4H", "1H") else 5
    lookback_h = {"D1": 8760, "4H": 336, "1H": 72}.get(tf, 48)
    choch_h    = {"D1": 4320, "4H": 336, "1H": 72}.get(tf, 24)

    try:
        swings = detect_swings(sl, fractal_n=_fractal_n)
    except Exception:
        swings = []
    try:
        labels = classify_structure(swings)
    except Exception:
        labels = []
    try:
        # AUDIT FIX B-BOS-LOOKAHEAD: pass _fractal_n so BOS cannot fire during
        # bars that were used to confirm the underlying swing pivot.
        bos_events = detect_bos(sl, swings, labels, lookback_hours=lookback_h,
                                fractal_n=_fractal_n)
    except Exception:
        bos_events = []
    try:
        # BUG FIX (B-CHOCH-MISS): detect_choch() requires `trend` arg.
        # AUDIT FIX B-CHOCH-LOOKAHEAD: pass _fractal_n for same confirmation guard.
        choch_events = detect_choch(sl, swings, labels, trend="neutral",
                                    lookback_hours=choch_h, fractal_n=_fractal_n)
    except Exception:
        choch_events = []

    return {"structure": labels, "bos": bos_events, "choch": choch_events}


# ── Moment scanner ────────────────────────────────────────────────────────────

def scan_moments(
    symbol:       str,
    from_ts:      int,
    to_ts:        int,
    detail:       bool = False,
) -> list[dict]:
    """
    Walk D1 bars in the given range and detect major structural events.

    Returns a list of moment dicts:
        {
            "date":      "2025-08-05",
            "ts":        1754352000,
            "kind":      "D1_CHOCH_BEARISH",
            "phase":     "DISTRIBUTION",
            "detail":    "D1 Change of Character — bearish (distribution begins)",
        }
    """
    print(f"\nLoading D1 and 4H data for {symbol}...", flush=True)
    df_d1 = _load_tf(symbol, "D1")
    df_4h = _load_tf(symbol, "4H")

    if df_d1.empty:
        print(f"[WARN] No D1 data for {symbol}.")
        return []

    d1_ts  = df_d1["ts_unix"].values.astype(np.int64)
    h4_ts  = df_4h["ts_unix"].values.astype(np.int64) if not df_4h.empty else np.array([])

    # Filter D1 bars to the requested date range
    from_idx = int(np.searchsorted(d1_ts, from_ts, side="left"))
    to_idx   = int(np.searchsorted(d1_ts, to_ts,   side="right"))

    warmup   = max(_LOOKBACK, FRACTAL_GUARD * 3)
    scan_start = max(warmup, from_idx)
    scan_end   = to_idx

    if scan_start >= len(df_d1):
        print(f"[WARN] No bars in range {from_ts}–{to_ts}.")
        return []

    moments: list[dict] = []

    # Track previous state so we only emit on *changes*
    prev_phase         = None
    prev_d1_choch_ts   = None
    prev_d1_bos_ts     = None
    prev_h4_choch_ts   = None
    prev_h4_bos_ts     = None

    total = scan_end - scan_start
    for i, idx in enumerate(range(scan_start, scan_end)):
        current_ts = int(d1_ts[idx])
        dt_str     = datetime.datetime.fromtimestamp(current_ts,
                         tz=datetime.timezone.utc).strftime("%Y-%m-%d")

        if i % max(1, total // 20) == 0:
            print(f"  Scanning {dt_str}  ({i}/{total})", flush=True)

        # Build D1 snapshot up to this bar
        d1_snap = _build_tf_snapshot(df_d1, idx, "D1")

        # Build 4H snapshot up to the same timestamp
        h4_snap: dict = {"structure": [], "bos": [], "choch": []}
        if len(h4_ts) > 0:
            h4_end_idx = int(np.searchsorted(h4_ts, current_ts, side="right"))
            if h4_end_idx > 0:
                h4_snap = _build_tf_snapshot(df_4h, h4_end_idx, "4H")

        phase = detect_market_phase(d1_snap["structure"])

        # ── Phase transition ───────────────────────────────────────────────
        if phase != prev_phase and prev_phase is not None:
            moments.append({
                "date":   dt_str,
                "ts":     current_ts,
                "kind":   f"PHASE_CHANGE",
                "phase":  phase,
                "detail": f"Market phase changed: {prev_phase} → {phase}",
            })
        prev_phase = phase

        # ── D1 CHoCH ──────────────────────────────────────────────────────
        if d1_snap["choch"]:
            last_choch = d1_snap["choch"][-1]
            if isinstance(last_choch, dict):
                event_ts = last_choch.get("time", 0)
                if event_ts and event_ts != prev_d1_choch_ts:
                    prev_d1_choch_ts = event_ts
                    ev_dt = datetime.datetime.fromtimestamp(
                        event_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                    direction = last_choch.get("direction", "neutral")
                    moments.append({
                        "date":   ev_dt,
                        "ts":     event_ts,
                        "kind":   f"D1_CHOCH_{direction.upper()}",
                        "phase":  phase,
                        "detail": (
                            f"D1 Change of Character — {direction} "
                            f"({'distribution begins' if direction == 'bearish' else 'accumulation begins'})"
                        ),
                    })

        # ── D1 BOS ────────────────────────────────────────────────────────
        if d1_snap["bos"]:
            last_bos = d1_snap["bos"][-1]
            if isinstance(last_bos, dict):
                event_ts = last_bos.get("time", 0)
                if event_ts and event_ts != prev_d1_bos_ts:
                    prev_d1_bos_ts = event_ts
                    ev_dt = datetime.datetime.fromtimestamp(
                        event_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                    direction = last_bos.get("direction", "neutral")
                    moments.append({
                        "date":   ev_dt,
                        "ts":     event_ts,
                        "kind":   f"D1_BOS_{direction.upper()}",
                        "phase":  phase,
                        "detail": f"D1 Break of Structure — {direction} (trend continuation confirmed)",
                    })

        # ── 4H CHoCH ──────────────────────────────────────────────────────
        if h4_snap["choch"] and detail:
            last = h4_snap["choch"][-1]
            if isinstance(last, dict):
                event_ts = last.get("time", 0)
                if event_ts and event_ts != prev_h4_choch_ts:
                    prev_h4_choch_ts = event_ts
                    ev_dt = datetime.datetime.fromtimestamp(
                        event_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                    direction = last.get("direction", "neutral")
                    moments.append({
                        "date":   ev_dt,
                        "ts":     event_ts,
                        "kind":   f"4H_CHOCH_{direction.upper()}",
                        "phase":  phase,
                        "detail": f"4H Change of Character — {direction}",
                    })

        # ── 4H BOS ────────────────────────────────────────────────────────
        if h4_snap["bos"] and detail:
            last = h4_snap["bos"][-1]
            if isinstance(last, dict):
                event_ts = last.get("time", 0)
                if event_ts and event_ts != prev_h4_bos_ts:
                    prev_h4_bos_ts = event_ts
                    ev_dt = datetime.datetime.fromtimestamp(
                        event_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
                    direction = last.get("direction", "neutral")
                    moments.append({
                        "date":   ev_dt,
                        "ts":     event_ts,
                        "kind":   f"4H_BOS_{direction.upper()}",
                        "phase":  phase,
                        "detail": f"4H Break of Structure — {direction}",
                    })

    # De-duplicate by (kind, ts) and sort chronologically
    seen   = set()
    unique = []
    for m in sorted(moments, key=lambda x: x["ts"]):
        key = (m["kind"], m["ts"])
        if key not in seen:
            seen.add(key)
            unique.append(m)

    return unique


# ── Current state summary ─────────────────────────────────────────────────────

def _current_summary(symbol: str) -> dict:
    """Return the current market phase and most recent structural event."""
    df_d1 = _load_tf(symbol, "D1")
    df_4h = _load_tf(symbol, "4H")

    current_ts = int(datetime.datetime.now(datetime.timezone.utc).timestamp())

    d1_snap: dict = {"structure": [], "bos": [], "choch": []}
    h4_snap: dict = {"structure": [], "bos": [], "choch": []}

    if not df_d1.empty:
        d1_snap = _build_tf_snapshot(df_d1, len(df_d1), "D1")
    if not df_4h.empty:
        h4_snap = _build_tf_snapshot(df_4h, len(df_4h), "4H")

    phase = detect_market_phase(d1_snap["structure"])

    fake_state = {
        "d1": {"choch": d1_snap["choch"], "bos": d1_snap["bos"]},
        "4h": {"choch": h4_snap["choch"], "bos": h4_snap["bos"]},
    }
    struct = detect_structure_event(fake_state, current_ts)

    # Compute human-readable time since last major event
    event_ts   = current_ts - struct["bars_since"] * 300   # 300s per 5M bar
    days_since = struct["bars_since"] * 300 / 86400
    event_dt   = datetime.datetime.fromtimestamp(event_ts,
                     tz=datetime.timezone.utc).strftime("%Y-%m-%d")

    return {
        "current_phase":   phase,
        "last_event":      struct["event"],
        "last_direction":  struct["direction"],
        "bars_since":      struct["bars_since"],
        "days_since":      round(days_since, 1),
        "approx_date":     event_dt,
    }


# ── Report printer ────────────────────────────────────────────────────────────

def print_report(symbol: str, moments: list[dict], summary: dict) -> None:
    print(f"\n{'='*68}")
    print(f"  Major Moments: {symbol}")
    print(f"{'='*68}")

    if not moments:
        print("  No major structural moments detected in this date range.")
    else:
        for m in moments:
            kind_str = m["kind"].replace("_", " ")
            print(f"\n  {m['date']}  [{kind_str}]")
            print(f"    {m['detail']}")
            print(f"    Phase at time: {m['phase']}")

    print(f"\n{'─'*68}")
    print(f"  Current State: {symbol}")
    print(f"{'─'*68}")
    print(f"  Current phase       : {summary['current_phase']}")
    print(f"  Last major event    : {summary['last_event']} ({summary['last_direction']})")
    print(f"  Event approx. date  : {summary['approx_date']}")
    print(f"  Days since event    : {summary['days_since']} days  ({summary['bars_since']} 5M bars)")
    print(f"{'='*68}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    today = datetime.date.today().isoformat()
    p = argparse.ArgumentParser(
        description="struct-ai Moment Finder — detect major structural events in historical data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--symbol",  default="USD/JPY",
                   help="Forex pair (default: USD/JPY)")
    p.add_argument("--from",    dest="from_date", default=None,
                   metavar="YYYY-MM-DD",
                   help="Start date (default: earliest available)")
    p.add_argument("--to",      dest="to_date",   default=today,
                   metavar="YYYY-MM-DD",
                   help=f"End date (default: today {today})")
    p.add_argument("--detail",  action="store_true",
                   help="Include 4H events (not just D1)")
    p.add_argument("--json",    action="store_true",
                   help="Output raw JSON")
    return p.parse_args()


def _to_ts(date_str: str, end_of_day: bool = False) -> int:
    dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59)
    return int(dt.replace(tzinfo=datetime.timezone.utc).timestamp())


def main() -> None:
    args = _parse_args()

    from_ts = _to_ts(args.from_date) if args.from_date else 0
    to_ts   = _to_ts(args.to_date, end_of_day=True)

    moments = scan_moments(
        symbol   = args.symbol,
        from_ts  = from_ts,
        to_ts    = to_ts,
        detail   = args.detail,
    )

    summary = _current_summary(args.symbol)

    if args.json:
        out = {"symbol": args.symbol, "moments": moments, "current": summary}
        print(json.dumps(out, indent=2))
    else:
        print_report(args.symbol, moments, summary)


if __name__ == "__main__":
    main()
