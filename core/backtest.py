import json, sys
import numpy as np, pandas as pd
from core.config import BOOKS, HOLDOUT, ROOT, SLIP, TRIALS
from core.data import history, load
from core.risk import net_r, size
from core.strategy import PATTERNS, entries, exits, panel, regime, simulate

def all_trades(raw):
    rows = []
    for s, f in panel(raw).items():
        S, X = entries(f), exits(f)
        for p in PATTERNS:
            sig, i = S[p].values, 0
            while i < len(f) - 1:
                if not sig[i]:
                    i += 1
                    continue
                px, stop, out, j, st = simulate(f, X, p, i)
                if st == "CLOSED":
                    rows.append((p, s, f.index[i], f.index[j], px, stop, out, f.gap.iloc[i], f.adv.iloc[i]))
                i = j
    return pd.DataFrame(rows, columns="pattern symbol day exit px stop out gap adv".split())

def net(t, book, slip=SLIP):
    q = [size(book, x.px, x.stop, x.gap, x.adv) for x in t.itertuples()]
    return np.array([net_r(x.px, x.stop, x.out, k, slip) if k else np.nan for x, k in zip(t.itertuples(), q)])

def lower_bound(t):
    """Resamples whole weeks, because trades in the same week are one market move."""
    w = t.groupby(t["day"].dt.to_period("W")).r.agg(["sum", "count"]).values
    s = w[np.random.default_rng(7).integers(0, len(w), (5000, len(w)))].sum(axis=1)
    return float(np.quantile(s[:, 0] / s[:, 1], .05 / TRIALS))

def shrunk(r):
    return float(r.mean() * len(r) / (len(r) + 50))

def main(open_holdout):
    uni = pd.read_csv(ROOT / "nifty200.csv").Symbol
    nifty, vix = (history(s, days=3650, cache=True) for s in ("Nifty 50", "India VIX"))
    raw = {s: d for s in uni if (d := load(s, days=3650, cache=True)) is not None and len(d) > 300}
    for s, d in raw.items():
        g = (d.open / d.close.shift() - 1).abs()
        if g.max() > .2:
            print("CHECK for unadjusted split:", s, g.idxmax().date())
    t = all_trades(raw)
    t["r"], t["r2"] = net(t, BOOKS["paper"]), net(t, BOOKS["paper"], 2 * SLIP)
    t = t.dropna(subset=["r"])
    t["regime"] = regime(nifty, vix).reindex(t["day"]).values
    mkt = nifty.close.asof(t["exit"]).values / nifty.close.asof(t["day"]).values - 1
    t["alpha"] = t.r * (t.px - t.stop) / t.px - mkt            # vs holding Nifty on the same days
    ev = {}
    for p in PATTERNS:
        a, b = t[(t.pattern == p) & (t["exit"] < HOLDOUT)], t[(t.pattern == p) & (t["day"] >= HOLDOUT)]
        if len(a) < 30:
            ev[p] = {"n": len(a), "mean": 0, "lo": 0, "ok": False, "small_ok": False, "regime": {}}
            continue
        lo, years = lower_bound(a), float((a.groupby(a["day"].dt.year).r.mean() > 0).mean())
        train = len(a) >= 100 and lo > .05 and years >= .7 and a.r2.mean() > 0 and a.alpha.mean() > 0
        held = open_holdout and len(b) >= 20 and b.r.mean() > 0
        caps = {c: round(float(np.nanmean(net(a, (c, .02, 2)))), 3) for c in (10_000, 25_000, 50_000, 100_000)}
        ev[p] = {"n": len(a), "win": round(float((a.r > 0).mean()), 3), "mean": round(shrunk(a.r), 3),
                 "lo": round(lo, 3), "years_positive": round(years, 2), "alpha": round(float(a.alpha.mean()), 4),
                 "train_ok": bool(train), "ok": bool(train and held),
                 "small_ok": bool(net_ok(caps, BOOKS["real"][0])), "net_r_by_capital": caps,
                 "regime": {g: round(shrunk(x.r), 3) for g, x in a.groupby("regime") if len(x) >= 30}}
        if open_holdout:
            ev[p]["holdout_mean"] = round(float(b.r.mean()), 3) if len(b) else None
    (ROOT / "evidence.json").write_text(json.dumps(ev, indent=1))
    print(json.dumps(ev, indent=1))

def net_ok(caps, capital):
    """Positive at the largest tested capital that you actually have."""
    return caps[max(c for c in caps if c <= max(capital, min(caps)))] > 0

if __name__ == "__main__":
    main("--holdout" in sys.argv)
