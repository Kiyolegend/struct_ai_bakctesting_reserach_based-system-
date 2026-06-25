"""
BOS Engine — Break of Structure.
Pinned copy. Flat imports (no relative package prefix).
FIX B2: Replaced per-element pd.Timestamp(t).timestamp() loop with vectorised
         df["ts_unix"].astype("int64") — 30-100× faster per call.

AUDIT FIX B-BOS-LOOKAHEAD (v3):
    The engine previously scanned for a BOS from `swing_idx + 1`, but a ZigZag
    pivot at slice-index `i` is only CONFIRMED at bar `i + fractal_n` — it needs
    `fractal_n` future bars inside the slice to verify it is the highest/lowest
    of its symmetric window.  Scanning from `swing_idx + 1` therefore allowed a
    BOS event to fire during bars [swing_idx+1 … swing_idx+fractal_n-1] that were
    used to confirm the very swing that defines the BOS level.  That is pure
    look-ahead bias: in real-time you did not yet know about the swing.

    Fix: scan starts at `swing_idx + fractal_n + 1` so the first eligible bar for
    a BOS is the one immediately after the swing's confirmation bar.

    The `fractal_n` parameter defaults to 5 (the 15M/5M value used throughout the
    live Struct.ai system) and must be passed by callers that use a different
    value (3 for D1/4H/1H).
"""
import pandas as pd


def detect_bos(
    df: pd.DataFrame,
    swings: list,
    structure_labels: list,
    trend: str = "neutral",
    lookback_hours: int = 48,
    fractal_n: int = 5,          # AUDIT FIX B-BOS-LOOKAHEAD
) -> list:
    if not swings or not structure_labels or len(df) == 0:
        return []

    bos_events = []
    closes = df["close"].values
    highs  = df["high"].values
    lows   = df["low"].values
    # FIX B2: ts_unix is already Unix-seconds int — avoid slow pd.Timestamp per element
    times_arr = df["ts_unix"].astype("int64").tolist()

    broken_levels: set = set()

    for label_item in structure_labels:
        level     = label_item["price"]
        label     = label_item["label"]
        swing_idx = label_item["index"]

        if level in broken_levels:
            continue

        # AUDIT FIX B-BOS-LOOKAHEAD: start scanning AFTER the swing is confirmed.
        # A swing at index `swing_idx` is confirmed only once `fractal_n` bars
        # beyond it are in the slice.  Bars [swing_idx+1 … swing_idx+fractal_n]
        # were consumed to confirm the swing and are therefore not valid BOS bars.
        scan_start = swing_idx + fractal_n + 1

        for i in range(scan_start, len(df)):
            candle_time = times_arr[i]
            close       = closes[i]

            if label in ("HH", "LH", "EQH") and close > level:
                if trend in ("bullish", "neutral"):
                    bos_events.append({
                        "time":          candle_time,
                        "price":         round(level, 5),
                        "direction":     "bullish",
                        "label":         "BOS \u2191",
                        "level_broken":  round(level, 5),
                        "wick_extreme":  round(float(highs[i]), 5),
                    })
                broken_levels.add(level)
                break

            if label in ("LL", "HL", "EQL") and close < level:
                if trend in ("bearish", "neutral"):
                    bos_events.append({
                        "time":          candle_time,
                        "price":         round(level, 5),
                        "direction":     "bearish",
                        "label":         "BOS \u2193",
                        "level_broken":  round(level, 5),
                        "wick_extreme":  round(float(lows[i]), 5),
                    })
                broken_levels.add(level)
                break

    # AUDIT FIX B-BOS-EVENT-ORDER: sort events by ascending timestamp before the
    # lookback filter.  BOS events are appended in structure_labels iteration order
    # (oldest swing first), but the bar at which a level is actually broken is not
    # guaranteed to be in the same chronological order as swing creation — in a
    # ranging market a newer swing's level can be triggered before an older swing's.
    # Sorting ensures events[-1] is always the most recently triggered BOS event.
    bos_events.sort(key=lambda e: e.get("time", 0))

    if times_arr:
        cutoff    = times_arr[-1] - (lookback_hours * 3600)
        bos_events = [e for e in bos_events if e["time"] >= cutoff]
    return bos_events
