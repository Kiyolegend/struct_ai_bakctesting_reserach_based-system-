"""
research/moment_detector.py — Market Moment Detector
=====================================================
Labels every bar with 4 dimensions:
  1. Market Phase  — TREND_UP | TREND_DOWN | DISTRIBUTION | ACCUMULATION | RANGING
  2. Session       — LONDON | NY | OVERLAP | ASIAN | OFF
  3. Volatility    — HIGH | NORMAL | LOW  (ATR vs 20-bar rolling average)
  4. Struct Event  — POST_D1_CHOCH | POST_D1_BOS | POST_4H_CHOCH | POST_4H_BOS | NEUTRAL
                     plus bars_since and direction of that event

Zero dependency on backtest_engine.py internals — reads only the state dict
and an optional entry-TF dataframe that is already in memory during replay.
"""

from __future__ import annotations

import datetime
from typing import Optional

import numpy as np


# ── 1. Market Phase ───────────────────────────────────────────────────────────

def detect_market_phase(d1_structure: Optional[list], lookback: int = 15) -> str:
    """
    Classify market phase from the D1 structure label list.

    Each item in d1_structure is expected to be a dict with a "label" key
    (values: HH, HL, LH, LL, EQH, EQL) as returned by classify_structure().

    Returns one of:
      TREND_UP     — consecutive HH/HL with no LH/LL in the tail
      TREND_DOWN   — consecutive LH/LL with no HH/HL in the tail
      DISTRIBUTION — recent HH immediately followed by LH (topping)
      ACCUMULATION — recent LL immediately followed by HL (bottoming)
      RANGING      — no consistent sequence
    """
    if not d1_structure:
        return "RANGING"

    # Extract label strings, skip non-dict or empty items
    labels: list[str] = []
    tail = d1_structure[-lookback:] if len(d1_structure) >= lookback else d1_structure
    for item in tail:
        if isinstance(item, dict):
            lbl = item.get("label", "")
            if lbl:
                labels.append(lbl)

    if len(labels) < 3:
        return "RANGING"

    # FIX B-PHASE-INTERLEAVE: collect the most recent qualifying DISTRIBUTION and
    # ACCUMULATION candidate independently, then return whichever is at the higher
    # pivot index (i.e., more recent in the label sequence).
    #
    # Previously, the DISTRIBUTION scan ran first and returned immediately on the
    # first match, so any qualifying DISTRIBUTION pair — even an old one — always
    # beat a more recent ACCUMULATION pattern.  The fix decouples the two scans
    # and selects the winner by recency, not by code order.
    #
    # Each scan still:
    #   1. Runs right→left so the MOST RECENT qualifying pair of that type is found.
    #   2. Applies a recency guard (last 6 pivots).
    #   3. Applies a recovery guard (no subsequent invalidating pivot after the pair).

    dist_idx: Optional[int] = None
    for i in range(len(labels) - 2, -1, -1):
        if labels[i] == "HH" and labels[i + 1] == "LH":
            if i >= len(labels) - 6:          # must be recent (last 6 pivots)
                if "HH" not in labels[i + 2:]:
                    dist_idx = i
                    break                      # right→left: first match = most recent

    accum_idx: Optional[int] = None
    for i in range(len(labels) - 2, -1, -1):
        if labels[i] == "LL" and labels[i + 1] == "HL":
            if i >= len(labels) - 6:
                if "LL" not in labels[i + 2:]:
                    accum_idx = i
                    break

    # If both patterns found, the one at the higher pivot index is more recent → wins.
    # If only one pattern found, return it unconditionally.
    if dist_idx is not None and accum_idx is not None:
        return "DISTRIBUTION" if dist_idx > accum_idx else "ACCUMULATION"
    if dist_idx is not None:
        return "DISTRIBUTION"
    if accum_idx is not None:
        return "ACCUMULATION"

    # Count last 10 pivots
    tail10 = labels[-10:]
    hh = tail10.count("HH")
    hl = tail10.count("HL")
    lh = tail10.count("LH")
    ll = tail10.count("LL")

    # TREND_UP: bullish pivots only — no bearish pivots in tail
    if lh == 0 and ll == 0 and (hh + hl) >= 3:
        return "TREND_UP"

    # TREND_DOWN: bearish pivots only — no bullish pivots in tail
    if hh == 0 and hl == 0 and (lh + ll) >= 3:
        return "TREND_DOWN"

    return "RANGING"


# ── 2. Session ────────────────────────────────────────────────────────────────

def detect_session(ts_unix: int) -> str:
    """
    Classify the Forex trading session at the given Unix timestamp (UTC).

    Sessions (all UTC):
      Asian:   23:00 – 09:00
      London:  07:00 – 17:00
      NY:      13:00 – 22:00
      Overlap: 13:00 – 17:00  (London + NY, highest liquidity)
      OFF:     everything else (17:00 – 23:00 dead zone)

    Returns: LONDON | NY | OVERLAP | ASIAN | OFF
    """
    if not ts_unix:
        return "OFF"
    try:
        dt   = datetime.datetime.fromtimestamp(ts_unix, tz=datetime.timezone.utc)
        hour = dt.hour

        # FIX B-SESSION-INCONSISTENCY: align boundaries with _classify_session()
        # in backtest_engine.py so research session labels match the trading-session
        # gates used by the strategies.
        #   london: 07:00–15:59 UTC (was 07:00–16:59 — 1-hour mismatch)
        #   ny:     12:00–20:59 UTC (was 13:00–21:59 — 1-hour mismatch at both ends)
        # The discrepancy caused trades at hours 12, 16, and 21 UTC to receive
        # incorrect session labels in research output.
        in_london = 7 <= hour < 16
        in_ny     = 12 <= hour < 21
        in_asian  = hour >= 23 or hour < 9

        if in_london and in_ny:
            return "OVERLAP"
        if in_london:
            return "LONDON"
        if in_ny:
            return "NY"
        if in_asian:
            return "ASIAN"
        return "OFF"
    except Exception:
        return "OFF"


# ── 3. Volatility ─────────────────────────────────────────────────────────────

def detect_volatility(
    df_entry,
    bar_idx: int,
    atr_period: int = 14,
    avg_period: int = 20,
) -> str:
    """
    Classify bar volatility relative to its 20-bar ATR average.

    Works on any timeframe DataFrame that has high/low/close columns.
    (Called with the entry-TF dataframe that is already in memory.)

    Returns: HIGH | NORMAL | LOW
      HIGH   — current bar's True Range > 1.5× the 20-bar Wilder ATR average
      LOW    — current bar's True Range < 0.5× the 20-bar Wilder ATR average
      NORMAL — otherwise

    BUG FIX (B-VOL): Previously compared Wilder-smoothed ATR to its own rolling
    average. Wilder's formula dampens a single bar's impact by 1/atr_period, so
    a single quiet bar only shifts the ATR by ~7% — never enough to cross the 0.5×
    LOW threshold. The fix compares the raw True Range of the current bar against
    the smoothed ATR baseline. This makes HIGH and LOW detection symmetrically
    responsive to individual bar conditions, which is the correct semantic for
    "is THIS bar high/low volatility?".
    """
    if df_entry is None:
        return "NORMAL"
    try:
        need = atr_period + avg_period + 5
        start = max(0, bar_idx - need)
        end   = bar_idx + 1
        if end <= start:
            return "NORMAL"

        sl = df_entry.iloc[start:end]
        if len(sl) < atr_period + 2:
            return "NORMAL"

        high  = sl["high"].values
        low   = sl["low"].values
        close = sl["close"].values

        # True Range: max of H-L, |H-Cprev|, |L-Cprev|
        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:]  - close[:-1]),
            ),
        )

        if len(tr) < atr_period + avg_period:
            return "NORMAL"

        # Wilder's smoothed ATR — used only to build the baseline average
        atr_vals: list[float] = []
        atr_val = float(np.mean(tr[:atr_period]))
        for i in range(atr_period, len(tr)):
            atr_val = (atr_val * (atr_period - 1) + float(tr[i])) / atr_period
            atr_vals.append(atr_val)

        # FIX B-VOL-CIRCULAR: we need avg_period+1 ATR values so that the current
        # bar's Wilder-ATR update (atr_vals[-1]) can be excluded from the baseline.
        # atr_vals[-1] was computed by folding tr[-1] (current bar) into the
        # Wilder smoother — using it as part of the denominator makes avg_atr
        # circular: the current bar partially raises or lowers its own baseline.
        # The fix computes the baseline over atr_vals[-(avg_period+1):-1] —
        # the previous avg_period pure-historical ATR values, before the current
        # bar's TR was folded in.
        if len(atr_vals) < avg_period + 1:
            return "NORMAL"

        # BUG FIX (B-VOL): compare the raw TR of the current bar to the smoothed
        # ATR average (baseline). Wilder ATR is too slow to catch single-bar
        # spikes or dips — the raw TR reflects the actual bar volatility.
        # FIX B-VOL-CIRCULAR: exclude atr_vals[-1] (updated with current bar's TR)
        current_tr = float(tr[-1])
        avg_atr    = float(np.mean(atr_vals[-(avg_period + 1):-1]))

        if avg_atr <= 0:
            return "NORMAL"

        ratio = current_tr / avg_atr
        if ratio > 1.5:
            return "HIGH"
        if ratio < 0.5:
            return "LOW"
        return "NORMAL"

    except Exception:
        return "NORMAL"


# ── 4. Structure Event ────────────────────────────────────────────────────────

_BAR_SECS_5M = 300   # 5 minutes in seconds — base unit for bars_since


def detect_structure_event(state: dict, current_ts: int) -> dict:
    """
    Find the most recent significant structural event across D1 and 4H,
    returning the label, bars_since (in 5M-equivalent bars), and direction.

    Priority + recency sorting:
      - Most recent event wins (smallest bars_since).
      - On a tie, D1 CHoCH > D1 BOS > 4H CHoCH > 4H BOS.

    Returns:
      {"event": "POST_D1_CHOCH", "bars_since": 12, "direction": "bearish"}
    """
    candidates: list[tuple[int, int, str, str]] = []   # (priority, bars_since, label, direction)

    def _add(events: list, label: str, priority: int) -> None:
        if not events:
            return
        # FIX B-STRUCT-EVENT-STALE: pick the event with the maximum timestamp,
        # not blindly events[-1].  For CHoCH lists the bearish event is always
        # appended first by the engine (see B-CHOCH-EVENT-ORDER), so events[-1]
        # is unconditionally the bullish event — which may be significantly older
        # than the bearish event.  Using max(time) ensures we always pick the
        # most recent structural event regardless of list insertion order.
        last = max(
            (e for e in events if isinstance(e, dict)),
            key=lambda e: e.get("time", 0),
            default=None,
        )
        if last is None:
            return
        event_ts = last.get("time", 0)
        if event_ts and current_ts:
            bars = max(0, int((current_ts - event_ts) / _BAR_SECS_5M))
        else:
            bars = 999
        direction = last.get("direction", "neutral")
        candidates.append((priority, bars, label, direction))

    d1  = state.get("d1") or {}
    h4  = state.get("4h") or {}

    _add(d1.get("choch") or [], "POST_D1_CHOCH", 0)
    _add(d1.get("bos")   or [], "POST_D1_BOS",   1)
    _add(h4.get("choch") or [], "POST_4H_CHOCH", 2)
    _add(h4.get("bos")   or [], "POST_4H_BOS",   3)

    if not candidates:
        return {"event": "NEUTRAL", "bars_since": 999, "direction": "neutral"}

    # Best = smallest bars_since; tiebreak = smallest priority number (highest rank)
    best = min(candidates, key=lambda x: (x[1], x[0]))
    return {
        "event":      best[2],
        "bars_since": best[1],
        "direction":  best[3],
    }


# ── 5. Full Moment Tag ────────────────────────────────────────────────────────

def tag_moment(
    state:    dict,
    df_entry=None,
    bar_idx:  int = -1,
) -> dict:
    """
    Produce all 4 moment dimensions for a given state snapshot.

    Parameters:
        state     — state dict as returned by build_state()
        df_entry  — entry-timeframe DataFrame (5M for scalp, 1H for swing).
                    Pass None when running outside the replay loop.
        bar_idx   — current positional index into df_entry.
                    Pass -1 when df_entry is None.

    Returns:
        {
            "market_phase":      "DISTRIBUTION",
            "session":           "LONDON",
            "volatility":        "HIGH",
            "structure_event":   "POST_D1_CHOCH",
            "struct_bars_since": 12,
            "struct_direction":  "bearish",
        }
    """
    # BUG FIX (B-TAG-TS): guard against non-numeric reference_ts values
    # (e.g. a stray string in the state dict).  int() on a non-numeric string
    # raises ValueError; wrap it so tag_moment degrades gracefully to ts=0.
    try:
        current_ts: int = int(state.get("reference_ts") or 0)
    except (TypeError, ValueError):
        current_ts = 0

    # 1. Market phase from D1 structure pivot labels
    d1_structure = (state.get("d1") or {}).get("structure") or []
    market_phase = detect_market_phase(d1_structure)

    # 2. Session from the bar's UTC timestamp
    session = detect_session(current_ts)

    # 3. Volatility from ATR on the entry-TF bars
    if df_entry is not None and bar_idx >= 0:
        volatility = detect_volatility(df_entry, bar_idx)
    else:
        volatility = "NORMAL"

    # 4. Most recent structural event
    struct = detect_structure_event(state, current_ts)

    return {
        "market_phase":      market_phase,
        "session":           session,
        "volatility":        volatility,
        "structure_event":   struct["event"],
        "struct_bars_since": struct["bars_since"],
        "struct_direction":  struct["direction"],
    }
