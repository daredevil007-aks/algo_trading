import numpy as np, pandas as pd

MAX_DAYS = {"P1_pullback": 10, "P2_breakout": 120, "P3_squeeze": 20, "P4_leader": 120, "P5_candle": 10}
PATTERNS = list(MAX_DAYS)

def features(d):
    f = d.copy()
    o, h, l, c = d.open, d.high, d.low, d.close
    for n in (5, 20, 50, 200):
        f[f"sma{n}"] = c.rolling(n).mean()
    ch = c.diff()
    up = ch.clip(lower=0).ewm(alpha=.5, adjust=False).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=.5, adjust=False).mean()
    f["rsi2"] = 100 * up / (up + dn)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    f["hi55"], f["lo20"] = h.rolling(55).max().shift(), l.rolling(20).min().shift()
    sd = c.rolling(20).std()
    bw = sd / f.sma20
    f["bb_up"] = f.sma20 + 2 * sd
    f["sq"] = (bw == bw.rolling(126).min()).astype(float).rolling(5).max().shift()
    f["vol50"] = d.volume.rolling(50).mean()
    f["adv"] = (c * d.volume).rolling(20).mean()
    f["gap"] = -(o / c.shift() - 1).rolling(252, min_periods=100).quantile(.05).clip(upper=0)
    f["mom"] = c.pct_change(126)
    body, top, bot = (c - o).abs(), np.maximum(o, c), np.minimum(o, c)
    engulf = (c > o) & (c.shift() < o.shift()) & (c >= o.shift()) & (o <= c.shift())
    hammer = (bot - l >= 2 * body) & (h - top <= body) & (body > 0)
    f["candle"] = engulf | hammer
    return f

def panel(raw):
    F = {s: features(d) for s, d in raw.items()}
    rs = pd.DataFrame({s: f.mom for s, f in F.items()}).rank(axis=1, pct=True)
    for s, f in F.items():
        f["rs"] = rs[s]                  # relative-strength percentile in the universe
    return F

def entries(f):
    up = f.close > f.sma200
    return pd.DataFrame({
        "P1_pullback": up & (f.rsi2 < 10),
        "P2_breakout": (f.close > f.hi55) & (f.volume > 1.5 * f.vol50),
        "P3_squeeze": (f.sq == 1) & (f.close > f.bb_up),
        "P4_leader": (f.rs >= .8) & (f.rs.shift() < .8) & (f.close > f.sma50),
        "P5_candle": up & f.candle & ((f.low - f.sma50).abs() <= f.atr)})

def exits(f):
    quick = f.close > f.sma5
    return pd.DataFrame({
        "P1_pullback": quick, "P2_breakout": f.close < f.lo20, "P3_squeeze": f.close < f.sma20,
        "P4_leader": (f.rs < .6) | (f.close < f.sma50), "P5_candle": quick})

def simulate(f, X, p, i):
    """Signal at close of bar i, entry at next open, stop 2 ATR, exit at the open after the rule fires."""
    o, l, x, n = f.open.values, f.low.values, X[p].values, len(f)
    px = o[i + 1]
    stop = px - 2 * f.atr.values[i]
    for j in range(i + 1, n):
        if l[j] <= stop:
            return px, stop, min(o[j], stop), j, "CLOSED"      # a gap fills at the worse open
        if x[j] or j - i >= MAX_DAYS[p]:
            if j + 1 < n:
                return px, stop, o[j + 1], j + 1, "CLOSED"
            return px, stop, f.close.values[j], j, "EXIT_DUE"
    return px, stop, f.close.values[-1], n - 1, "OPEN"

def regime(nifty, vix):
    trend = np.where(nifty.close > nifty.close.rolling(200).mean(), "UP", "DOWN")
    pct = vix.close.reindex(nifty.index).ffill().rolling(252, min_periods=100).rank(pct=True)
    vol = np.select([pct < 1 / 3, pct < 2 / 3], ["LOW", "MID"], "HIGH")
    return pd.Series([f"{t}_{v}" for t, v in zip(trend, vol)], index=nifty.index)
