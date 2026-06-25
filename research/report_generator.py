"""
research/report_generator.py — Research Report Generator
=========================================================
Reads research_output.json and produces:
  1. Strategy × Market Phase win-rate matrix (per symbol)
  2. Session breakdown
  3. Volatility breakdown
  4. Structure-event breakdown (time-since-last-D1/4H event)

Usage:
    python research/report_generator.py                          # reads research_output.json
    python research/report_generator.py --input my_output.json  # custom file
    python research/report_generator.py --symbol USD/JPY        # filter to one pair
"""

from __future__ import annotations

import sys
import os
import json
import argparse
from collections import defaultdict
from typing import Optional

# Fix: force UTF-8 on Windows so box-drawing chars print correctly
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT = os.path.join(ROOT, "research_output.json")

PHASE_ORDER   = ["TREND_UP", "TREND_DOWN", "DISTRIBUTION", "ACCUMULATION", "RANGING"]
SESSION_ORDER = ["LONDON", "OVERLAP", "NY", "ASIAN", "OFF", "UNKNOWN"]
VOL_ORDER     = ["HIGH", "NORMAL", "LOW"]
STRUCT_ORDER  = ["POST_D1_CHOCH", "POST_D1_BOS", "POST_4H_CHOCH", "POST_4H_BOS", "NEUTRAL"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _wr_str(wins: int, total: int) -> str:
    if total == 0:
        return "  —  "
    pct = wins / total * 100
    return f"{pct:4.0f}% ({total})"


def _best_worst(by_strategy: dict[str, tuple[int, int]]) -> tuple[str, str]:
    """Return (best_code, worst_code) by win rate ignoring strategies with 0 trades."""
    valid = [(code, w, n) for code, (w, n) in by_strategy.items() if n > 0]
    if not valid:
        return ("—", "—")
    best  = max(valid, key=lambda x: x[1] / x[2])
    worst = min(valid, key=lambda x: x[1] / x[2])
    return (best[0], worst[0])


def _divider(width: int = 72) -> str:
    return "─" * width


# ── Matrix builder ────────────────────────────────────────────────────────────

def _build_matrix(
    trades: list[dict],
    row_key: str,
    row_order: list[str],
    strategies: list[str],
) -> dict:
    """
    Returns:
      {
        row_value: {strategy_code: (wins, total)},
        ...
      }
    """
    matrix: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for t in trades:
        moment  = t.get("moment") or {}
        val     = moment.get(row_key, "UNKNOWN")
        code    = t.get("strategy", "?")
        result  = t.get("result", "")
        if result == "OPEN_AT_END":
            continue
        if code in strategies:
            matrix[val][code][1] += 1
            if result == "TP":
                matrix[val][code][0] += 1
    return {k: {c: tuple(v) for c, v in sv.items()} for k, sv in matrix.items()}


def _print_matrix(
    title: str,
    matrix: dict,
    row_order: list[str],
    strategies: list[str],
    row_label: str = "Phase",
) -> None:
    col_w   = 14
    row_w   = 20
    header  = f"{'':>{row_w}}"
    for s in strategies:
        header += f"  {s:^{col_w}}"
    print(f"\n{title}")
    print(_divider(len(header)))
    print(header)
    print(_divider(len(header)))

    for row_val in row_order:
        if row_val not in matrix:
            continue
        row_data = matrix[row_val]
        line = f"{row_val:<{row_w}}"
        for code in strategies:
            w, n = row_data.get(code, (0, 0))
            line += f"  {_wr_str(w, n):^{col_w}}"
        print(line)

    # Best / Worst row
    print(_divider(len(header)))
    best_line  = f"{'Best strategy:':<{row_w}}"
    worst_line = f"{'Worst strategy:':<{row_w}}"
    for row_val in row_order:
        if row_val not in matrix:
            continue
        row_data = matrix[row_val]
        by_s = {code: row_data.get(code, (0, 0)) for code in strategies}
        best, worst = _best_worst(by_s)
        best_line  += f"  {best:^{col_w}}"
        worst_line += f"  {worst:^{col_w}}"
    print(best_line)
    print(worst_line)


# ── Structure-event bucketed report ──────────────────────────────────────────

def _print_struct_breakdown(trades: list[dict], strategies: list[str]) -> None:
    """
    Groups trades by structure event and prints the win-rate matrix.
    Also shows a 'bars_since' bucket breakdown (<= 24H, 24–72H, 72H+).
    """
    col_w = 14
    row_w = 20

    bucket_def = [("≤ 24H",  0,    288),
                  ("24–72H", 288,  864),
                  ("72H+",   864, 99999)]

    print(f"\nStructure-Event Breakdown (time since last D1/4H break)")
    print(_divider(70))

    for struct_label in STRUCT_ORDER:
        relevant = [
            t for t in trades
            if (t.get("moment") or {}).get("structure_event") == struct_label
            and t.get("result") != "OPEN_AT_END"
        ]
        if not relevant:
            continue

        print(f"\n  {struct_label} ({len(relevant)} total trades)")
        header = f"  {'Time bucket':<18}"
        for s in strategies:
            header += f"  {s:^{col_w}}"
        print(header)

        for label, lo, hi in bucket_def:
            bucket = [
                t for t in relevant
                if lo <= (t.get("moment") or {}).get("struct_bars_since", 999) < hi
            ]
            if not bucket:
                continue
            line = f"  {label:<18}"
            for code in strategies:
                st = [t for t in bucket if t.get("strategy") == code]
                w  = sum(1 for t in st if t.get("result") == "TP")
                line += f"  {_wr_str(w, len(st)):^{col_w}}"
            print(line)


# ── Main report ───────────────────────────────────────────────────────────────

def generate_report(
    data: dict,
    symbol_filter: Optional[str] = None,
) -> None:
    all_trades: list[dict] = []

    if "trades" in data:
        # Single-symbol output format
        all_trades = data["trades"]
    elif "symbols" in data:
        # Multi-symbol portfolio format
        for sym, sym_data in data["symbols"].items():
            if symbol_filter and sym != symbol_filter:
                continue
            for t in sym_data.get("trades", []):
                t["symbol"] = t.get("symbol", sym)
                all_trades.append(t)
    else:
        print("[ERROR] Unrecognised research_output.json format.")
        return

    if not all_trades:
        print("[INFO] No trades found in research output.")
        return

    # Filter out trades without moment data
    tagged  = [t for t in all_trades if t.get("moment")]
    untagged = len(all_trades) - len(tagged)
    if untagged:
        print(f"[WARN] {untagged} trades have no moment tag — excluded from report.")

    symbols    = sorted(set(t.get("symbol", "UNKNOWN") for t in tagged))
    strategies = sorted(set(t.get("strategy", "?") for t in tagged))

    if symbol_filter:
        symbols = [s for s in symbols if s == symbol_filter]

    for sym in symbols:
        # BUG FIX (B-REPORT-SYM): use the same default as the symbols-list
        # comprehension above.  Without the "UNKNOWN" default, trades that have
        # no "symbol" key return None here, so None == "UNKNOWN" is always False
        # and every trade is silently dropped even though it appeared in the
        # symbols list.
        sym_trades = [t for t in tagged if t.get("symbol", "UNKNOWN") == sym]
        if not sym_trades:
            continue

        closed = [t for t in sym_trades if t.get("result") != "OPEN_AT_END"]
        total_trades = len(closed)
        wins         = sum(1 for t in closed if t.get("result") == "TP")
        wr           = wins / total_trades * 100 if total_trades else 0

        print(f"\n{'='*72}")
        print(f"  {sym}  —  {total_trades} closed trades  |  Overall WR: {wr:.1f}%")
        print(f"{'='*72}")

        sym_strats = sorted(set(t.get("strategy", "?") for t in sym_trades))

        # 1. Strategy × Market Phase
        phase_matrix = _build_matrix(sym_trades, "market_phase", PHASE_ORDER, sym_strats)
        _print_matrix(
            f"\n{sym}  —  Strategy × Market Phase",
            phase_matrix, PHASE_ORDER, sym_strats,
        )

        # 2. Strategy × Session
        sess_matrix = _build_matrix(sym_trades, "session", SESSION_ORDER, sym_strats)
        _print_matrix(
            f"\n{sym}  —  Strategy × Session",
            sess_matrix, SESSION_ORDER, sym_strats,
        )

        # 3. Strategy × Volatility
        vol_matrix = _build_matrix(sym_trades, "volatility", VOL_ORDER, sym_strats)
        _print_matrix(
            f"\n{sym}  —  Strategy × Volatility",
            vol_matrix, VOL_ORDER, sym_strats,
        )

        # 4. Structure-event breakdown
        _print_struct_breakdown(sym_trades, sym_strats)

    print(f"\n{'='*72}")
    print("  Report complete.")
    print(f"{'='*72}\n")


# ── CLI entry point ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Research Report Generator — reads research_output.json and prints analysis matrices",
    )
    p.add_argument(
        "--input", default=DEFAULT_INPUT,
        help=f"Path to research JSON (default: {DEFAULT_INPUT})",
    )
    p.add_argument(
        "--symbol", default=None,
        help="Filter report to one symbol (e.g. USD/JPY)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not os.path.isfile(args.input):
        print(f"[ERROR] File not found: {args.input}")
        print("Run:  python run_research.py   to generate research_output.json first.")
        sys.exit(1)

    with open(args.input, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    generate_report(data, symbol_filter=args.symbol)


if __name__ == "__main__":
    main()
