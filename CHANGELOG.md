# STRUCT.ai Backtester — Changelog

All bug fixes and improvements to the repo5 backtester, in order of release.

---

## v6 — B-VOL-CIRCULAR Fix (June 2025)

Single targeted fix to the volatility classifier's Wilder-ATR baseline.

### B-VOL-CIRCULAR (`research/moment_detector.py` · `detect_volatility`)

**What was wrong:**
The Wilder-ATR baseline used to classify a bar as HIGH/NORMAL/LOW volatility was
circular.  `atr_vals[-1]` is the Wilder-smoothed ATR **after** folding the current
bar's True Range into the smoother.  The old code included `atr_vals[-1]` in the
average that the current bar was then compared against — so the current bar
partially raised or lowered its own baseline.

Concretely: with `atr_period=14` and `avg_period=1`, a spike bar with TR = 1.511×
historical ATR should produce ratio 1.511 → HIGH.  The buggy baseline, which
included the Wilder update for that spike, produced ratio ≈ 1.457 → NORMAL.  The
bias is small for large `avg_period` values but grows to significance as
`avg_period` approaches 1.

There was also a secondary guard bug: the early-return guard was
`if len(atr_vals) < avg_period` (strict less-than), which allowed the code to
proceed with exactly `avg_period` ATR values — still a circular scenario because
the last of those values was computed from the current bar.

**Fix (2-line change):**
1. Guard tightened: `< avg_period` → `< avg_period + 1`
2. Baseline slice changed: `atr_vals[-avg_period:]` → `atr_vals[-(avg_period+1):-1]`

This guarantees the baseline average contains only the `avg_period` Wilder-ATR
values that predate the current bar, with `atr_vals[-1]` excluded entirely.

**New regression tests:** R91, R92, R93, R94

| Test | What it proves |
|------|---------------|
| R91 | Tightened guard fires for exactly `avg_period` ATR values → NORMAL before ratio is computed |
| R92 | 200× spike correctly classified HIGH with pure-historical baseline |
| R93 | 100× compression correctly classified LOW with pure-historical baseline |
| R94 | Circular reference is definitively broken (`avg_period=1` magnifies the effect; fixed code returns HIGH where buggy code returns NORMAL) |

---

## Walk-Forward Stability Guard (`backtest_engine.py` · `check_wf_stability`)

New utility function that acts as a go/no-go gate before deploying a strategy live.
Call it on the `results["walk_forward"]` dict returned by `BacktestEngine.run()`.

**What it checks:**

| Check | Default threshold | Flag raised |
|-------|------------------|-------------|
| OOS win-rate degradation | 15 percentage points | `WR_DEGRADED` |
| OOS profit-factor degradation | 0.30 absolute units | `PF_DEGRADED` |
| Minimum OOS trade count | 10 trades | `INSUFFICIENT_DATA` |

All three thresholds are configurable keyword arguments (`wr_threshold`, `pf_threshold`,
`min_oos_trades`).  Returns a structured dict with `passed` (bool), `flags` (list of
human-readable strings), and the raw IS/OOS metrics for logging.

**Usage example:**
```python
results = engine.run()
guard   = check_wf_stability(results["walk_forward"], wr_threshold=10.0)
if not guard["passed"]:
    print("DO NOT DEPLOY:", guard["flags"])
```

**New regression tests:** T47–T54

| Test | What it proves |
|------|---------------|
| T47 | Stable system (5 pp WR drop) passes default thresholds |
| T48 | 20 pp WR drop raises `WR_DEGRADED` |
| T49 | 0.5 PF drop raises `PF_DEGRADED` |
| T50 | Fewer than `min_oos_trades` raises `INSUFFICIENT_DATA` (WR/PF checks suppressed) |
| T51 | Custom strict threshold (5 pp) flags moderate 8 pp drop |
| T52 | Custom lenient threshold (25 pp) passes same 8 pp drop |
| T53 | Both WR and PF degraded → exactly two flags returned simultaneously |
| T54 | Result dict always contains all required output keys |

---

## Test Coverage

| Version | Tests | New in version |
|---------|-------|----------------|
| v1 | 120 | — |
| v2 | 180 | +60 |
| v3 | 241 | +61 |
| v4 | 243 | +2 |
| v5 | 253 | +10 |
| v6 | 257 | +4 (R91–R94) |
| v7 | **265** | +8 (T47–T54) |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v5 — Research-Mode Bug-Fix Audit (June 2025)

Four research-mode bugs identified in an independent audit and proven against the
test suite.  No backtesting, statistics, strategy logic, or live-trading behaviour
is affected — all four bugs were confined to the research/reporting pipeline.

### B-PHASE-INTERLEAVE (`research/moment_detector.py` · `detect_market_phase`)

**What was wrong:**
The DISTRIBUTION scan (HH→LH) ran first and returned immediately on its first
qualifying match — before the ACCUMULATION scan ever ran.  When both patterns
were present in the label sequence, DISTRIBUTION always won regardless of which
pattern was more recent.  Example: a sequence `[HH, LH, LL, HL]` (distribution
then accumulation) returned `"DISTRIBUTION"` even though the ACCUMULATION pair at
indices 2–3 was more recent than the DISTRIBUTION pair at 0–1.

**Fix:**
Both scans now collect their best candidate independently (most recent qualifying
pair, same recency + recovery guards as before).  After both scans, the candidate
at the **higher pivot index** (= more recent) is returned.  If only one pattern
qualifies, it is returned as before.

**New regression tests:** R81, R82

---

### B-STRUCT-EVENT-STALE (`research/moment_detector.py` · `detect_structure_event._add`)

**What was wrong:**
The inner `_add()` function always picked `events[-1]` — the last element of the
event list — assuming it was the most recent event.  For CHoCH lists this
assumption is violated: the bearish CHoCH event is always appended first by the
engine (see B-CHOCH-EVENT-ORDER below), so `events[-1]` is unconditionally the
bullish event.  If the bearish event was more recent, `_add()` returned a stale
`bars_since` value for the CHoCH candidate, corrupting the recency-based selection
in `detect_structure_event`.

**Fix:**
`_add()` now uses `max(events, key=lambda e: e.get("time", 0))` to pick the event
with the largest timestamp, regardless of list insertion order.

**New regression tests:** R83, R84

---

### B-CHOCH-EVENT-ORDER (`engines/choch_engine.py` · `detect_choch`)

**What was wrong:**
`detect_choch` processes the bearish CHoCH branch first (break below last HL) and
the bullish branch second (break above last LH).  Events are appended in that code
order, not in chronological trigger order.  When `trend="neutral"` and both
branches fire, the returned list is always `[bearish_event, bullish_event]` —
even when the bullish event fired at an earlier bar.

**Fix:**
`choch_events.sort(key=lambda e: e.get("time", 0))` is applied after both branches
run, before the lookback filter.  This ensures the list is always in ascending
trigger-time order, so `events[-1]` is the most recent CHoCH regardless of
direction.

**New regression test:** R85

---

### B-BOS-EVENT-ORDER (`engines/bos_engine.py` · `detect_bos`)

**What was wrong:**
BOS events are appended as the outer loop iterates through `structure_labels` in
swing-creation order (oldest swing first).  The bar at which a level is actually
broken is not guaranteed to be in the same chronological order as swing creation.
In ranging or reversing markets, a newer swing's level can be triggered before an
older swing's level, producing a misordered list where `events[-1]` is not the
most recently triggered BOS.

**Fix:**
`bos_events.sort(key=lambda e: e.get("time", 0))` applied before the lookback
filter, identical to the CHoCH fix.

**New regression test:** R86

---

### B-SESSION-INCONSISTENCY (`research/moment_detector.py` · `detect_session`)

**What was wrong:**
`detect_session()` (used by research/reporting) and `_classify_session()` (used by
the backtesting engine to gate trades) used different session boundary hours:

| Session | `_classify_session` | old `detect_session` |
|---------|--------------------|--------------------|
| London end  | 16:00 UTC | 17:00 UTC |
| NY start    | 12:00 UTC | 13:00 UTC |
| NY end      | 21:00 UTC | 22:00 UTC |

This caused three one-hour windows to receive incorrect session labels in research:
- **12:00–12:59 UTC** → research tagged `LONDON`; engine treated as `london+ny` (OVERLAP)
- **16:00–16:59 UTC** → research tagged `OVERLAP`; engine treated as `ny` only
- **21:00–21:59 UTC** → research tagged `NY`; engine treated as no session (OFF)

**Fix:**
Updated `detect_session()` to use the same boundary hours as `_classify_session()`:
`in_london = 7 <= hour < 16`, `in_ny = 12 <= hour < 21`.  All 80 existing session
tests continue to pass; the three corrected hours now agree between both functions.

**New regression tests:** R87, R88, R89, R90

---

## Test Coverage

| Version | Tests |
|---------|-------|
| v1 | 120 |
| v2 | 180 |
| v3 | 241 |
| v4 | 243 |
| v5 | **253** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v4 — Post-16-Audit Follow-Up (June 2025)

Two additional bugs found during the full 16-audit deep inspection.

### A6 — MC-OPEN-AT-END (`backtest_engine.py` · `_compute_monte_carlo`)

**What was wrong:**
The Monte Carlo simulation shuffled the PnL of *every* trade, including trades
closed with `OPEN_AT_END`. An `OPEN_AT_END` trade is not a completed trade — it
is marked to market at the last bar's close price when the replay window ends.
That value is unrealised and arbitrary (it depends purely on when the backtest
stops). Mixing it into the shuffle contaminates the path distribution and biases
the p5/p50/p95 equity bands up or down depending on whether open positions were
in profit or loss at the cutoff.

**Fix:**
Filter `OPEN_AT_END` trades before building `pnl_values`. The Monte Carlo now
shuffles only realised TP and SL outcomes.

**Regression test:** `MATH11`

---

### A7 — B-BY-STRATEGY-WIN-RATE-DENOM (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
The v3 audit (A3) fixed the *top-level* win rate to use `wins + losses` as its
denominator instead of `all-closed`. The *per-strategy* `by_strategy` block was
never updated — it still used `snc` (all closed, including any `MANUAL_CLOSE`
trades) as the denominator and computed losses as `snc - wins` rather than an
explicit count of `SL` trades. In normal operation (only TP / SL / OPEN_AT_END)
the numbers came out identical, masking the inconsistency.

**Fix:**
Added an explicit `sl` list to the per-strategy block. `losses` is now
`len(sl)` and `win_rate` uses `len(sw) + len(sl)` as its denominator —
identical logic to the top-level fix.

**Regression test:** `MATH12`

---

## v3 — 16-Audit Deep Review

Full 16-category audit. Five fixes applied.

### A1 — B-NAN (`backtest_engine.py` · `build_state`)

**What was wrong:**
A single bar with `NaN` or `inf` in `high`, `low`, `close`, or `open` caused
the fractal max/min to be `NaN`. Because `NaN == NaN` is `False`, the pivot was
either never recorded or appended as a `NaN` price, silently propagating
incorrect levels through structure, BOS, CHoCH, and zone detection.

**Fix:**
`build_state` now filters out any row where a price column contains `NaN` or
`±inf` before passing the slice to the engines. If fewer than 10 clean bars
remain for a given timeframe, that TF is skipped for the current bar.

---

### A2 — B-EXPECTANCY (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
The stats output had no expectancy field. Win rate and profit factor alone do
not quantify edge size — a strategy with 70% win rate and tiny wins can still
lose money.

**Fix:**
`_compute_stats` now returns an `expectancy` field:
```
expectancy = WR × avg_win_pnl − (1 − WR) × avg_loss_pnl
```
A positive expectancy confirms a statistical edge per trade.

---

### A3 — B-WIN-RATE-DENOM (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
Win rate was computed as `wins / all-closed`. If any trade carried an unexpected
result tag (e.g. `MANUAL_CLOSE`) it would land in `all-closed` but not in
`wins` or `losses`, silently diluting the win rate.

**Fix:**
Denominator changed to `len(wins) + len(losses)`. In normal operation
(TP / SL / OPEN_AT_END only) the result is identical.

---

### A4 — B-INTRA-CACHE-DOC (`backtest_engine.py` · `build_state`)

**What was wrong:**
The 5M engine cache (which reuses engine output for the 2nd and 3rd bar of each
15-minute window) was undocumented. Reviewers reading the code could not tell
whether the cache hit represented stale data or a deliberate trade-off.

**Fix:**
Documented in comments: the 1-bar (5-min) staleness is intentional. All
strategy freshness windows are ≥ 30 minutes, so 5 minutes of staleness does
not affect signal correctness.

---

### A5 — B-REPAINT-DOC (`engines/zigzag_engine.py`)

**What was wrong:**
The ZigZag engine's fractal repainting behaviour was undocumented. The last
`fractal_n` bars of any slice are never pivot candidates — they need `fractal_n`
future bars within the slice to confirm the fractal. This is expected behaviour
for any fractal-based system, but it looked like a bug without documentation.

**Fix:**
Documented as correct behaviour. Pivots older than `fractal_n` bars are stable
and will not repaint when new bars arrive.

---

## v2 — Walk-Forward + Monte Carlo

### N1 — Walk-Forward Validation
Added 70/30 in-sample / out-of-sample split. Each segment runs independently
with fresh module state to prevent data leakage between periods.

### N2 — Monte Carlo Simulation
Added 1000-iteration PnL shuffle. Returns p5/p50/p95 equity bands and
`prob_positive` — the fraction of shuffled paths that ended in profit.

### N3 — `_replay_bars()` Refactor
Extracted the bar-replay loop into a shared helper used by the full run,
in-sample, and out-of-sample segments.

### N4 — Entry TF Auto-Detect Fix
Removed a redundant compound condition that caused the entry timeframe
auto-detection to fail for mixed scalp/swing strategy lists.

### N5 — Scalp Strategy Audit
Confirmed no critical logic bugs in scalp1–6. The news filter indent in scalp5
is cosmetic only.

---

## v1 — Core Fixes

### F1 — O(log n) Slice (`build_state`)
Replaced `O(n)` boolean mask slicing with `np.searchsorted` — `O(log n)` per
timeframe per bar. Primary performance fix for the replay loop.

### F2 — Module-Level State Reset
Strategy modules carry module-level cooldown/dedup state (`_fired_today`,
`_fired_swings`, `_pending_sw4`). Without a reset between runs, a previous
backtest or live session would contaminate the next run's signal logic. Added
`_reset_strategy_state()` called at the start of every replay segment.

### F3 — None Entry/SL/TP Guard
Strategies that return `None` for `sl` or `tp` no longer crash the engine —
trades with missing levels are silently skipped.

### F4 — Profit Factor Division-by-Zero Guard
`_compute_stats` now returns `999.0` when gross loss is zero (all-winner run)
and `0.0` when both gross win and gross loss are zero.

### F5 — Zone Visited Scoping Fix
`zone_visited` was computed before `current_price` was set in some code paths,
reading a stale `0.0` value. Moved the computation to after `current_price` is
finalised.

### F6 — TF Key Pre-Initialisation
`build_state` now pre-fills all TF keys with empty dicts before the engine loop.
Strategies that access `state["d1"]` on bars where D1 data is not yet available
no longer raise `KeyError`.

### F7 — Same-Bar TP/SL Priority
When both TP and SL levels are touched on the same bar, TP is checked first
(benefit of the doubt). Previously the order depended on which branch was
written first.

### F8 — SL/TP Sanity Check
Trades where `SL` and `TP` are on the wrong sides of the entry price are
rejected before being opened. BUY must have `SL < entry < TP`; SELL vice-versa.

### B-BOS-LOOKAHEAD (`engines/bos_engine.py`)
The BOS engine previously scanned for a level break starting from
`swing_idx + 1`. A ZigZag pivot at index `i` is only confirmed once `fractal_n`
bars beyond it are available — scanning from `swing_idx + 1` allowed BOS events
to fire on bars that were used to confirm the pivot itself (pure look-ahead).

**Fix:** `scan_start = swing_idx + fractal_n + 1`

### B-CHOCH-LOOKAHEAD (`engines/choch_engine.py`)
Same issue as B-BOS-LOOKAHEAD. Same fix.

### B2/B3/B4 — Vectorised Timestamp Conversion
All three engines (`bos_engine.py`, `choch_engine.py`, `zigzag_engine.py`)
previously called `pd.Timestamp(t).timestamp()` inside inner loops — 30–100×
slower than accessing the already-integer `ts_unix` column directly. Replaced
with `df["ts_unix"].astype("int64")` (vectorised, called once per engine call).

---

## Test Coverage

| Version | Tests |
|---------|-------|
| v1 | 120 |
| v2 | 180 |
| v3 | 241 |
| v4 | **243** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```
