"""
run_research.py — Research Run Mode
====================================
Runs all strategies on all (or specified) pairs with moment-tagging enabled,
then exports a single research_output.json containing every trade annotated
with its 4-dimensional market moment tag.

The existing backtest functionality is untouched — this script simply sets
research_mode=True on BacktestEngine which activates the moment tagger inside
the replay loop.  When research_mode=False (the default), BacktestEngine
behaves 100% identically to before.

Usage:
    python run_research.py
        Runs all 10 strategies on all 5 pairs → research_output.json

    python run_research.py --symbol USD/JPY
        Single pair only

    python run_research.py --strategies SC1 SC2 SC5
        Subset of strategies

    python run_research.py --symbol EUR/USD --strategies SC2 --no-wf --no-mc
        Fast single-pair single-strategy run without walk-forward or MC

    python run_research.py --output my_results.json
        Write to custom output file

    python run_research.py --report
        Run research then immediately generate the report

Options:
    --symbol      Symbol (default: all 5 pairs)
    --portfolio   Explicit flag to run all 5 pairs (same as default)
    --strategies  Space-separated strategy codes (default: all 10)
    --lot         Lot size (default: 0.02)
    --no-wf       Disable walk-forward (faster)
    --no-mc       Disable Monte Carlo (faster)
    --output      Output JSON path (default: research_output.json)
    --report      Generate report immediately after the run
    --debug       Verbose strategy debug output
"""

from __future__ import annotations

import sys
import os
import json
import argparse
import datetime

# Fix: force UTF-8 on Windows so Unicode chars don't crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

from backtest_engine import BacktestEngine, STRATEGY_MAP

PORTFOLIO_SYMBOLS = ["USD/JPY", "EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"]
DEFAULT_OUTPUT    = os.path.join(ROOT, "research_output.json")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="struct-ai Research Runner — moment-tagged multi-pair backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--symbol",     default=None,
                   help="Single symbol to run (default: all 5 pairs)")
    p.add_argument("--portfolio",  action="store_true",
                   help="Run all 5 pairs (same as default, explicit flag)")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGY_MAP.keys()),
                   metavar="CODE",
                   help="Strategy codes (default: all 10)")
    p.add_argument("--lot",        type=float, default=0.02,
                   help="Lot size (default: 0.02)")
    p.add_argument("--no-wf",      action="store_true",
                   help="Disable walk-forward validation")
    p.add_argument("--no-mc",      action="store_true",
                   help="Disable Monte Carlo simulation")
    p.add_argument("--output",     default=DEFAULT_OUTPUT,
                   help=f"Output JSON path (default: {DEFAULT_OUTPUT})")
    p.add_argument("--report",     action="store_true",
                   help="Generate report immediately after run")
    p.add_argument("--debug",      action="store_true",
                   help="Enable verbose strategy debug output")
    return p.parse_args()


# ── Runner ────────────────────────────────────────────────────────────────────

def run_research(
    symbols:    list[str],
    strategies: list[str],
    lot_size:   float = 0.02,
    walk_forward: bool = True,
    monte_carlo:  bool = False,   # MC disabled by default in research mode — saves time
    debug:        bool = False,
) -> dict:
    """
    Run BacktestEngine with research_mode=True on each symbol.
    Returns a portfolio dict ready for JSON serialisation.
    """
    run_ts  = datetime.datetime.now(datetime.timezone.utc).isoformat()
    results: dict = {
        "run_timestamp": run_ts,
        "strategies":    strategies,
        "symbols":       {},
    }

    for sym in symbols:
        print(f"\n{'#'*64}")
        print(f"#  Research run: {sym}  ({len(strategies)} strategies)")
        print(f"{'#'*64}\n")

        engine = BacktestEngine(
            symbol       = sym,
            strategies   = strategies,
            lot_size     = lot_size,
            debug        = debug,
            walk_forward = walk_forward,
            monte_carlo  = monte_carlo,
            research_mode = True,          # ← activates moment tagging
        )

        try:
            sym_result = engine.run()
        except Exception as exc:
            print(f"[ERROR] {sym} failed: {exc}")
            results["symbols"][sym] = {"error": str(exc), "trades": []}
            continue

        # Keep only the data we need: trades (with moments) + top-level stats
        # Strip huge equity_curve and MC percentile arrays to keep the JSON lean
        slim = {
            "symbol":         sym_result.get("symbol"),
            "strategies":     sym_result.get("strategies"),
            "total_trades":   sym_result.get("total_trades"),
            "win_rate":       sym_result.get("win_rate"),
            "total_pnl":      sym_result.get("total_pnl"),
            "profit_factor":  sym_result.get("profit_factor"),
            "by_strategy":    sym_result.get("by_strategy"),
            "trades":         sym_result.get("trades", []),
        }

        # Attach moment summary counts
        trades = slim["trades"]
        tagged = sum(1 for t in trades if t.get("moment"))
        print(f"\n  Moment tags attached: {tagged}/{len(trades)} trades")

        results["symbols"][sym] = slim

    # Flatten all trades into a top-level list for convenience
    all_trades: list[dict] = []
    for sym_data in results["symbols"].values():
        all_trades.extend(sym_data.get("trades", []))
    results["all_trades_count"] = len(all_trades)
    results["tagged_trades_count"] = sum(1 for t in all_trades if t.get("moment"))

    return results


# ── Serialisation ─────────────────────────────────────────────────────────────

def _default_serialiser(obj):
    """JSON fallback for numpy / non-serialisable types.

    BUG FIX (B-SERIALISER): Previously checked .item before .tolist.
    numpy arrays also have an .item() method, but it raises ValueError for
    arrays with more than one element.  Checking .tolist first handles both
    numpy scalars (tolist() returns the Python scalar) and arrays correctly.
    """
    if hasattr(obj, "tolist"):        # numpy array OR numpy scalar
        return obj.tolist()
    if hasattr(obj, "item"):          # other numpy-like scalar without tolist
        return obj.item()
    return str(obj)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    # Determine symbols
    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = PORTFOLIO_SYMBOLS

    # Validate strategy codes
    bad = [s for s in args.strategies if s not in STRATEGY_MAP]
    if bad:
        print(f"[ERROR] Unknown strategy code(s): {bad}")
        print(f"  Valid codes: {list(STRATEGY_MAP.keys())}")
        sys.exit(1)

    print(f"\n{'='*64}")
    print(f"  struct-ai Research Runner")
    print(f"  Symbols    : {symbols}")
    print(f"  Strategies : {args.strategies}")
    print(f"  Lot size   : {args.lot}")
    print(f"  Walk-fwd   : {not args.no_wf}")
    print(f"  Output     : {args.output}")
    print(f"{'='*64}")

    results = run_research(
        symbols      = symbols,
        strategies   = args.strategies,
        lot_size     = args.lot,
        walk_forward = not args.no_wf,
        monte_carlo  = not args.no_mc,
        debug        = args.debug,
    )

    # Write JSON
    out_path = args.output
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=_default_serialiser)

    print(f"\n{'='*64}")
    print(f"  Research complete.")
    print(f"  Symbols run  : {len(results['symbols'])}")
    print(f"  Total trades : {results['all_trades_count']}")
    print(f"  Tagged trades: {results['tagged_trades_count']}")
    print(f"  Output file  : {out_path}")
    print(f"{'='*64}\n")

    if args.report:
        print("\nGenerating report...\n")
        from research.report_generator import generate_report
        generate_report(results)


if __name__ == "__main__":
    main()
