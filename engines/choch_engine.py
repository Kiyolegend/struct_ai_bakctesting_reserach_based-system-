"""
CHOCH Engine — Change of Character.
Pinned copy. Flat imports.
FIX B3: Replaced per-element pd.Timestamp(t).timestamp() loop with vectorised
         df["ts_unix"].astype("int64") — 30-100× faster per call.

AUDIT FIX B-CHOCH-LOOKAHEAD (v3):
    The engine previously scanned for a CHoCH from `swing_idx + 1`, but a
    ZigZag pivot at slice-index `i` is only CONFIRMED at bar `i + fractal_n`.
    The fractal algorithm needs `fractal_n` future bars to verify the pivot is
    the highest/lowest in its symmetric window.  Scanning from `swing_idx + 1`
    allowed CHoCH events to fire during bars [swing_idx+1 … swing_idx+fractal_n-1]
    that were part of the confirmation window — pure look-ahead bias.

    Fix: scan starts at `swing_idx + fractal_n + 1` so the first eligible bar
    for a CHoCH is the one immediately after the swing is confirmed.

    The `fractal_n` parameter defaults to 5 (the 15M/5M value) and must be
    passed by callers using a different TF-specific value (3 for D1/4H/1H).
"""
import pandas as pd


def detect_choch(
    df: pd.DataFrame,
    swings: list,
    structure_labels: list,
    trend: str,
    lookback_hours: int = 24,
    fractal_n: int = 5,          # AUDIT FIX B-CHOCH-LOOKAHEAD
) -> list:
    if not swings or not structure_labels or len(df) == 0:
        return []

    closes = df["close"].values
    highs  = df["high"].values
    lows   = df["low"].values
    # FIX B3: ts_unix is already Unix-seconds int — avoid slow pd.Timestamp per element
    times_arr = df["ts_unix"].astype("int64").tolist()

    choch_events = []

    last_hl = next((l for l in reversed(structure_labels) if l["label"] == "HL"), None)
    last_lh = next((l for l in reversed(structure_labels) if l["label"] == "LH"), None)

    if last_hl and trend in ("bullish", "neutral"):
        level     = last_hl["price"]
        swing_idx = last_hl["index"]
        # AUDIT FIX B-CHOCH-LOOKAHEAD: only scan after swing is confirmed
        scan_start = swing_idx + fractal_n + 1
        for i in range(scan_start, len(df)):
            if closes[i] < level:
                choch_events.append({
                    "time":         times_arr[i],
                    "price":        round(level, 5),
                    "direction":    "bearish",
                    "label":        "CHOCH",
                    "broken_label": "HL",
                    "wick_extreme": round(float(lows[i]), 5),
                })
                break

    if last_lh and trend in ("bearish", "neutral"):
        level     = last_lh["price"]
        swing_idx = last_lh["index"]
        # AUDIT FIX B-CHOCH-LOOKAHEAD: only scan after swing is confirmed
        scan_start = swing_idx + fractal_n + 1
        for i in range(scan_start, len(df)):
            if closes[i] > level:
                choch_events.append({
                    "time":         times_arr[i],
                    "price":        round(level, 5),
                    "direction":    "bullish",
                    "label":        "CHOCH",
                    "broken_label": "LH",
                    "wick_extreme": round(float(highs[i]), 5),
                })
                break

    # AUDIT FIX B-CHOCH-EVENT-ORDER: sort events by ascending timestamp before the
    # lookback filter.  The engine appends bearish CHoCH first (lines 46-61) and
    # bullish second (lines 63-78) regardless of which event's trigger time is later.
    # Without this sort, consumers that rely on events[-1] (e.g. detect_structure_event
    # in moment_detector.py) unconditionally receive the bullish event — not the most
    # recent one.  Sorting by time guarantees events[-1] is always the latest CHoCH.
    choch_events.sort(key=lambda e: e.get("time", 0))

    if times_arr:
        cutoff       = times_arr[-1] - (lookback_hours * 3600)
        choch_events = [e for e in choch_events if e["time"] >= cutoff]
    return choch_events
