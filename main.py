#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
file and writes {"ranked": [ids]} with at most 10 eligible games
(visits < 25,000) most likely to reach 100,000 visits within 30 days.

Method (fitted on the 12 public practice snapshots):
- Each game gets a breakout probability from a lognormal model of
  future-30-day visits / recent level, with class-specific fits:
  established growers (7+ days of history), short-history growers
  (4-6 days), and brand-new launches (<=3 days).
- One-day spikes are detected (a day >3x the previous day) and
  projected as a fast-decaying tail instead of growth.
- Week kind is estimated from the whole snapshot (platform drift,
  median growth, share of growers); on a dead week no game clears
  the bar and the answer is the empty list, which is the only
  passing answer there.
- Only games with P(breakout) >= 0.15 are picked, at most 10; on a
  viral-looking week up to 2 new launches are appended at the end.
  On a quiet-looking week (few established growers) the bar rises
  to 0.25 and the list is capped at 2, because with only 2-4
  breakouts in the week each extra pick dilutes the score more
  than it can add.

Stdlib only. Deterministic: no randomness, ties broken by game id.
"""

import json
import math
import os
import sys

THRESH = 0.15          # min P(breakout) for a grower pick
THRESH_QUIET = 0.25    # stricter bar on quiet-looking weeks (few breakouts:
                       # extra picks dilute the score more than they add)
MAX_QUIET = 2          # at most 2 picks on a quiet-looking week
QUIET_EST = 17         # established growers below this mark a quiet week
NEW_THRESH = 0.08      # min P(breakout) for a new-launch pick
NEW_CAP = 0.15         # new launches are a lottery; cap their P
NEW_SLOTS = 2          # new-launch slots, viral weeks only
MAX_PICKS = 10
VIRAL_EST = 26         # established growers that mark a viral week
SPIKE_JUMP = 3.0       # day-over-day jump that marks a one-day spike
SPIKE_TAIL = 2.0       # decaying tail multiple of the last spike day


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


def loglin_slope(xs):
    """Slope and fitted last value of log(xs) against time."""
    pts = [(i, math.log(x)) for i, x in enumerate(xs) if x > 0]
    n = len(pts)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, float(pts[0][1])
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den > 0 else 0.0
    return slope, math.exp(my + slope * (n - 1 - mx))


def geomean(xs):
    if not xs:
        return 0.0
    return math.exp(sum(math.log(max(1, x)) for x in xs) / len(xs))


def week_stats(games):
    """Whole-snapshot signals: platform drift, median growth, grower share."""
    big = [g for g in games if g["visits"] >= 25000] or games
    elig = [g for g in games if g["visits"] < 25000]
    ndays = min((len(g["daily_visits"]) for g in big), default=0)
    drift = 1.0
    if ndays >= 2:
        half = ndays // 2
        tot = [med([g["daily_visits"][i] for g in big]) for i in range(ndays)]
        drift = sum(tot[half:]) / max(1, sum(tot[:half]))
    slopes = []
    frac_n = 0
    est = 0
    for g in elig:
        nz = [x for x in g["daily_visits"] if x > 0]
        if len(nz) >= 5:
            s, _ = loglin_slope(nz)
            slopes.append(s)
            if s > 0.05:
                frac_n += 1
        if len(nz) >= 7:
            s, _ = loglin_slope(nz)
            if s > 0.08 and sum(g["daily_visits"][-3:]) / 3 > 300:
                est += 1
    return {
        "drift": drift,
        "med_slope": med(slopes),
        "frac": frac_n / max(1, len(slopes)),
        "est": est,
    }


def is_dead(ws):
    """Dead week: platform drifting down, growth negative, few growers."""
    votes = 0
    if ws["med_slope"] < -0.013:
        votes += 1
    if ws["drift"] < 1.0:
        votes += 1
    if ws["frac"] < 0.16:
        votes += 1
    return votes >= 2


def p_breakout(g, viral):
    """P(game reaches 100k visits in 30 days). Returns (p, kind)."""
    d = g["daily_visits"]
    vis = g["visits"]
    fav = g["favorites"] / max(1, vis)
    sess = g["avg_session_min"]
    need = 100000 - vis
    nz = [x for x in d if x > 0]
    if not nz:
        return 0.0, "none"
    spike_idx = None
    for k in range(1, len(nz)):
        if nz[k] > SPIKE_JUMP * nz[k - 1]:
            spike_idx = k
            break
    level = geomean(nz[-3:])
    if spike_idx is not None:
        # One-day spike: project the pre-spike level flat plus a
        # fast-decaying tail instead of extrapolating the spike.
        base = nz[:spike_idx]
        bl = geomean(base[-3:]) if base else float(nz[0])
        fut = bl * 30.0 + SPIKE_TAIL * nz[-1]
        mu = math.log(max(1.0, fut / max(1.0, bl)))
        z = (math.log(max(1.0, need / max(1.0, bl))) - mu) / 0.55
        return 1.0 - norm_cdf(z), "spike"
    n = len(nz)
    logneed = math.log(max(1.0, need / max(1.0, level)))
    if n <= 3:
        # Brand-new launch: level and history say little; staying
        # power (favorites share, session length) is the signal.
        mu = 4.02 + 5.72 * fav + 0.80 * (sess / 25.0) - 0.53 * math.log10(max(1.0, level))
        if viral:
            mu += 0.37
        z = (logneed - mu) / 0.92
        return min(1.0 - norm_cdf(z), NEW_CAP), "new"
    if n <= 6:
        slope, _ = loglin_slope(nz)
        mu = 4.15 + 4.74 * slope + 0.98 * fav + 0.33 * (sess / 25.0) - 0.46 * math.log10(max(1.0, level))
        if viral:
            mu += 0.40
        z = (logneed - mu) / 0.81
        return 1.0 - norm_cdf(z), "short"
    slope, _ = loglin_slope(nz[-10:])
    mu = 3.25 + 7.50 * slope + 1.61 * fav + 0.15 * (sess / 25.0)
    z = (logneed - mu) / 0.54
    return 1.0 - norm_cdf(z), "grower"


def rank(games):
    ws = week_stats(games)
    if is_dead(ws):
        return []
    viral = ws["est"] >= VIRAL_EST
    quiet = ws["est"] < QUIET_EST
    # On a quiet-looking week only 2-4 games break out, so each extra
    # pick dilutes the score more than it can add: raise the bar and
    # keep the list to the two surest games.
    thresh = THRESH_QUIET if quiet else THRESH
    maxp = MAX_QUIET if quiet else MAX_PICKS
    cands = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        p, kind = p_breakout(g, viral)
        cands.append((p, g["id"], kind))
    growers = sorted(
        (c for c in cands if c[2] != "new" and c[0] >= thresh),
        key=lambda c: (-c[0], c[1]),
    )
    picks = [c[1] for c in growers[:maxp]]
    if viral and len(picks) < MAX_PICKS:
        news = sorted(
            (c for c in cands if c[2] == "new" and c[0] >= NEW_THRESH),
            key=lambda c: (-c[0], c[1]),
        )
        for c in news[:NEW_SLOTS]:
            if len(picks) < MAX_PICKS:
                picks.append(c[1])
    return picks


def find_cases():
    """Locate the input file(s) and output dir for this run."""
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
        return [(in_path, os.path.join(out_dir, os.path.basename(in_path).rsplit(".", 1)[0] + ".out"))]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or os.environ.get("INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or os.environ.get("OUTPUT_DIR") or "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in")) if os.path.isdir(in_dir) else []
    return [(os.path.join(in_dir, n),
             os.path.join(out_dir, n.rsplit(".", 1)[0] + ".out")) for n in names]


def main():
    cases = find_cases()
    for in_path, out_path in cases:
        picks = []
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            games = snap.get("games", []) if isinstance(snap, dict) else []
            picks = rank(games)
        except Exception:
            picks = []
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
